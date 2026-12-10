//! Contexts, tensors and graphs.
//!
//! Soundness rule: every byte of memory backing a tensor is owned by the [`Context`] the tensor
//! was created in, and tensors and graphs borrow their context. So no tensor can outlive its data.
//! - Weights: [`Context::alloc_tensors`] allocates all not-yet-allocated tensors in a backend buffer
//!   that the context keeps until it is dropped.
//! - Mapped weights: [`Context::map_tensors_from_file`] maps a file and points tensors into the
//!   mapping through a non-owning buffer. The context owns the mapping too, and frees the buffer
//!   before the mapping (`Drop` body first, then fields), so the data outlives every tensor.
//! - Intermediates: [`Context::alloc_graph`] moves a [`ComputeAllocator`] into the context, once.
//!   The allocator can grow its buffer, so a context never runs it twice; get it back for the next
//!   step with [`Context::into_allocator`], which consumes the context (and so ends all borrows).

use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use std::ptr::NonNull;

use super::backend::BufferType;
use super::{GgmlError, ffi};

/// A node of [`Context::cast_shared`]: its source, its type and the cast.
pub(super) type SharedCast = (
    NonNull<ffi::ggml_tensor>,
    ffi::ggml_type,
    NonNull<ffi::ggml_tensor>,
);

/// A node of [`Context::shared_node`]: its source, its key and the node.
pub(super) type SharedNode = (
    NonNull<ffi::ggml_tensor>,
    &'static str,
    NonNull<ffi::ggml_tensor>,
);

/// A ggml context holding tensor and graph metadata (never tensor data itself).
pub struct Context {
    raw: NonNull<ffi::ggml_context>,
    buffers: RefCell<Vec<NonNull<ffi::ggml_backend_buffer>>>,
    allocator: RefCell<Option<Alloc>>,
    /// File mappings that mapped-weight buffers point into. `Drop::drop` frees the buffers
    /// first, then this field unmaps.
    mappings: RefCell<Vec<memmap2::MmapMut>>,
    /// [`Context::cast_shared`]'s nodes: (source, type, cast).
    pub(super) shared_casts: RefCell<Vec<SharedCast>>,
    /// [`Context::shared_node`]'s nodes: (source, key, node).
    pub(super) shared_nodes: RefCell<Vec<SharedNode>>,
    /// The metadata memory, when it came from [`META_POOL`] (ggml's own otherwise); it goes back
    /// there after `ggml_free`.
    meta: Option<MetaBuffer>,
    /// [`Context::index_names`]' index.
    names: std::sync::OnceLock<NameIndex>,
    /// ggml contexts are not thread-safe: Send, but not Sync.
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: the context and its buffers can move to another thread as a whole.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // Intermediates first, then weight buffers, then the metadata they describe.
        self.allocator.get_mut().take();
        unsafe {
            for b in self.buffers.get_mut().drain(..) {
                ffi::ggml_backend_buffer_free(b.as_ptr());
            }
            ffi::ggml_free(self.raw.as_ptr());
        }
        // ggml no longer points into it.
        if let Some(m) = self.meta.take() {
            m.give_back();
        }
    }
}

/// A context's tensors by name ([`Context::index_names`]), valid while ggml's used metadata
/// stays `used` bytes (no object made since).
struct NameIndex {
    used: usize,
    slots: std::collections::HashMap<String, TensorSlot>,
}

/// Contexts with at least this many bytes of metadata (graph contexts: a step graph's is about
/// 7 MB) take their metadata memory from [`META_POOL`].
pub(crate) const META_POOL_MIN: usize = 1 << 20;

/// Freed metadata buffers kept for the next context of the same size.
pub(crate) const META_POOL_KEEP: usize = 4;

/// Metadata memory of dropped big contexts ([`META_POOL_MIN`]), for the next ones: every step
/// graph build makes a context of [`crate::model`]'s 16384-node size (~7 MB), and a buffer
/// from here is already paged in, where a new allocation is page-faulted again as the graph
/// fills it and unmapped when it is freed. ggml initializes every object it places in the
/// buffer, so what a buffer held before never shows.
static META_POOL: std::sync::Mutex<Vec<MetaBuffer>> = std::sync::Mutex::new(Vec::new());

/// Buffers in [`META_POOL`] now (for tests).
#[cfg(test)]
pub(crate) fn meta_pool_len() -> usize {
    META_POOL.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Memory for a ggml context's metadata (ggml's `mem_buffer`), aligned as ggml's own.
struct MetaBuffer {
    ptr: NonNull<u8>,
    layout: std::alloc::Layout,
}

// SAFETY: plain memory, owned by one context (or the pool) at a time.
unsafe impl Send for MetaBuffer {}

impl MetaBuffer {
    /// ggml_aligned_malloc's alignment.
    const ALIGN: usize = 64;

    /// A buffer of `size` bytes: one from the pool if it holds one of that size.
    fn take(size: usize) -> Self {
        let mut pool = META_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = pool.iter().rposition(|m| m.layout.size() == size) {
            return pool.remove(i);
        }
        drop(pool);
        let layout =
            std::alloc::Layout::from_size_align(size, Self::ALIGN).expect("a metadata size");
        // SAFETY: a non-zero size (callers ask for at least META_POOL_MIN).
        let ptr = unsafe { std::alloc::alloc(layout) };
        Self {
            ptr: NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout)),
            layout,
        }
    }

    /// Back to the pool; when it is full, the oldest buffer there is freed.
    fn give_back(self) {
        let mut pool = META_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(self);
        let old = (pool.len() > META_POOL_KEEP).then(|| pool.remove(0));
        drop(pool);
        drop(old);
    }
}

impl Drop for MetaBuffer {
    fn drop(&mut self) {
        // SAFETY: allocated in `take` with this layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

/// ggml-cuda's `MATRIX_ROW_PADDING` (ggml-cuda/common.cuh): its quantized matmuls (MMQ) read
/// whole K tiles, so the last row of a tensor is read up to the next multiple of this many
/// elements.
const CUDA_MATRIX_ROW_PADDING: i64 = 512;

/// Bytes past the end of a mapped tensor of type `ty` with rows of `ne0` elements that must be
/// zero for a GPU to read it in place (`--host-experts`): ggml's CUDA buffers allocate and zero
/// this padding (`ggml_backend_cuda_buffer_type_get_alloc_size`), while in a file the next
/// tensor's bytes are there, and read as quantization scales they can be Inf or NaN, which
/// times the zero-padded activations poisons the result. 0 for unquantized types.
pub fn mapped_tail_padding(ty: ffi::ggml_type, ne0: i64) -> usize {
    // SAFETY: plain type-traits lookup.
    if !unsafe { ffi::ggml_is_quantized(ty) } || ne0 % CUDA_MATRIX_ROW_PADDING == 0 {
        return 0;
    }
    super::row_size(
        ty,
        (CUDA_MATRIX_ROW_PADDING - ne0 % CUDA_MATRIX_ROW_PADDING) as usize,
    )
}

impl Context {
    /// Room for `max_tensors` tensors and, if `max_graph_nodes > 0`, one graph of that size.
    pub fn new(max_tensors: usize, max_graph_nodes: usize) -> Self {
        // SAFETY: size queries.
        let mem = unsafe {
            let mut mem = ffi::ggml_tensor_overhead() * max_tensors.max(1);
            if max_graph_nodes > 0 {
                mem += ffi::ggml_graph_overhead_custom(max_graph_nodes, false);
            }
            // As ggml pads the size of memory it allocates itself (GGML_MEM_ALIGN, at most 16).
            mem.next_multiple_of(16)
        };
        // Big ones in pooled memory (see META_POOL), ggml allocating the rest itself.
        let meta = (mem >= META_POOL_MIN).then(|| MetaBuffer::take(mem));
        // SAFETY: ggml_init with no_alloc only stores metadata in mem_size bytes, in `meta`'s
        // buffer (mem bytes, aligned) when given: the context holds it until after ggml_free.
        let raw = unsafe {
            ffi::ggml_init(ffi::ggml_init_params {
                mem_size: mem,
                mem_buffer: meta
                    .as_ref()
                    .map_or(std::ptr::null_mut(), |m| m.ptr.as_ptr().cast()),
                no_alloc: true,
            })
        };
        Self {
            meta,
            names: std::sync::OnceLock::new(),
            raw: NonNull::new(raw).expect("ggml_init failed"),
            buffers: RefCell::new(Vec::new()),
            allocator: RefCell::new(None),
            mappings: RefCell::new(Vec::new()),
            shared_casts: RefCell::new(Vec::new()),
            shared_nodes: RefCell::new(Vec::new()),
            _not_sync: PhantomData,
        }
    }

    pub(crate) fn raw(&self) -> *mut ffi::ggml_context {
        self.raw.as_ptr()
    }

    /// How many more tensors this context's metadata memory holds (#1205: whether a step's
    /// graph has room for more nodes).
    pub fn tensors_left(&self) -> usize {
        // SAFETY: size queries of a live context.
        unsafe {
            let left = ffi::ggml_get_mem_size(self.raw()) - ffi::ggml_used_mem(self.raw());
            left / ffi::ggml_tensor_overhead()
        }
    }

    pub(crate) fn wrap(&self, t: *mut ffi::ggml_tensor) -> Tensor<'_> {
        Tensor {
            raw: NonNull::new(t).expect("ggml returned a null tensor (context full?)"),
            _ctx: PhantomData,
        }
    }

    /// A new tensor. `shape` is in ggml order: `shape[0]` is the contiguous dimension.
    pub fn new_tensor(&self, ty: ffi::ggml_type, shape: &[i64]) -> Tensor<'_> {
        assert!((1..=ffi::GGML_MAX_DIMS as usize).contains(&shape.len()));
        self.wrap(unsafe {
            ffi::ggml_new_tensor(self.raw(), ty, shape.len() as i32, shape.as_ptr())
        })
    }

    /// The tensor named `name` in this context. ggml compares the name with every tensor's in
    /// turn: for many lookups in a big context, keep [`Tensor::slot`]s and use
    /// [`Self::tensor_at`], or [`Self::index_names`] once its tensors are made.
    pub fn tensor(&self, name: &str) -> Option<Tensor<'_>> {
        if let Some(found) = self.indexed(name) {
            return found;
        }
        let c = std::ffi::CString::new(name).ok()?;
        let t = unsafe { ffi::ggml_get_tensor(self.raw(), c.as_ptr()) };
        NonNull::new(t).map(|raw| Tensor {
            raw,
            _ctx: PhantomData,
        })
    }

    /// Makes [`Self::tensor`] a hash lookup from now on, for a context whose tensors are all
    /// made and named (weight copies, cache and state pools, which every graph build looks up
    /// by name). It finds what ggml's search finds (the first tensor of a name); once a tensor
    /// is made later, ggml searches again, but a tensor renamed later is not seen: call it
    /// after the last [`Tensor::named`], once (later calls do nothing). Nothing is indexed when
    /// a name is not UTF-8.
    pub fn index_names(&self) {
        if self.names.get().is_some() {
            return;
        }
        let mut slots = std::collections::HashMap::new();
        // SAFETY: walks a live context's tensors; their names are NUL-terminated.
        unsafe {
            let mut t = ffi::ggml_get_first_tensor(self.raw());
            while let Some(raw) = NonNull::new(t) {
                let Ok(name) = std::ffi::CStr::from_ptr((*t).name.as_ptr()).to_str() else {
                    return;
                };
                slots.entry(name.to_owned()).or_insert(TensorSlot(raw));
                t = ffi::ggml_get_next_tensor(self.raw(), t);
            }
        }
        // SAFETY: a live context.
        let used = unsafe { ffi::ggml_used_mem(self.raw()) };
        let _ = self.names.set(NameIndex { used, slots });
    }

    /// [`Self::tensor`] through the name index, if there is one still valid.
    fn indexed(&self, name: &str) -> Option<Option<Tensor<'_>>> {
        let index = self.names.get()?;
        // SAFETY: a live context.
        if unsafe { ffi::ggml_used_mem(self.raw()) } != index.used {
            // Objects made since: ggml's search sees them.
            return None;
        }
        Some(index.slots.get(name).map(|s| Tensor {
            raw: s.0,
            _ctx: PhantomData,
        }))
    }

    /// The tensor of this context that `slot` was taken from ([`Tensor::slot`]), without a
    /// search.
    ///
    /// # Safety
    /// `slot` is a tensor of this context: ggml frees a tensor's metadata only with its
    /// context, so it stays valid for as long as the context lives.
    pub unsafe fn tensor_at(&self, slot: TensorSlot) -> Tensor<'_> {
        debug_assert!({
            // SAFETY: plain reads of a live context's metadata region.
            let (base, size) = unsafe {
                (
                    ffi::ggml_get_mem_buffer(self.raw()) as usize,
                    ffi::ggml_get_mem_size(self.raw()),
                )
            };
            (base..base + size).contains(&(slot.0.as_ptr() as usize))
        });
        Tensor {
            raw: slot.0,
            _ctx: PhantomData,
        }
    }

    /// Allocates every tensor of this context that has no memory yet in a new buffer of `buft`.
    /// Returns the buffer size in bytes (0 if there was nothing to allocate).
    pub fn alloc_tensors(&self, buft: BufferType) -> Result<usize, GgmlError> {
        // SAFETY: valid context and buffer type; the buffer is owned by self from here on.
        unsafe {
            let size = ffi::ggml_backend_alloc_ctx_tensors_from_buft_size(self.raw(), buft.raw());
            if size == 0 {
                return Ok(0);
            }
            let buf = ffi::ggml_backend_alloc_ctx_tensors_from_buft(self.raw(), buft.raw());
            let buf = NonNull::new(buf).ok_or(GgmlError::Alloc {
                bytes: size,
                buffer: buft.name(),
            })?;
            ffi::ggml_backend_buffer_set_usage(
                buf.as_ptr(),
                ffi::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
            );
            self.buffers.borrow_mut().push(buf);
            Ok(size)
        }
    }

    /// Places `t` (a tensor of this context with no memory yet) `offset` bytes into `buffer`,
    /// which this context owns from now on and frees when dropped, like the buffers of
    /// [`Self::alloc_tensors`]. For memory made outside ggml's allocators (see
    /// `crate::residency`).
    ///
    /// # Safety
    /// `buffer` must be a live buffer that nothing else frees, and `t` must fit in it from
    /// `offset`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) unsafe fn adopt_buffer(
        &self,
        t: Tensor<'_>,
        buffer: NonNull<ffi::ggml_backend_buffer>,
        offset: usize,
    ) -> Result<(), GgmlError> {
        self.buffers.borrow_mut().push(buffer);
        // SAFETY: per the contract; ggml checks that the tensor fits the buffer.
        let status = unsafe {
            let base = ffi::ggml_backend_buffer_get_base(buffer.as_ptr()).cast::<u8>();
            ffi::ggml_backend_tensor_alloc(buffer.as_ptr(), t.raw(), base.add(offset).cast())
        };
        if status == ffi::ggml_status_GGML_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(GgmlError::Alloc {
                bytes: t.nbytes(),
                buffer: "adopted buffer".into(),
            })
        }
    }

    /// Maps `file` copy-on-write (private; writes never reach the file) and places the named
    /// tensors of this context at the given byte offsets inside it, with no read: the data is
    /// whatever the page cache holds. `placements` is `(tensor name, file offset)`.
    ///
    /// Only for tensors that have no memory yet and are meant for the plain CPU backend. A
    /// tensor is mapped only if its offset is a multiple of ggml's tensor alignment (any offset
    /// for an `I8` tensor, whose elements are bytes: a safetensors checkpoint's FP8 n-gram table,
    /// which only the host reads) and its bytes lie inside the file; the others are left untouched (and unallocated) for the caller to
    /// load another way. Returns the indices into `placements` of the tensors that were mapped.
    ///
    /// A quantized tensor also gets its [`mapped_tail_padding`] zeroed in the (private) mapping,
    /// as a GPU reading it in place needs; one whose padding would run past the mapping's last
    /// page is not mapped. The padding is left alone where it overlaps another tensor mapped
    /// here.
    ///
    /// Soundness: the context keeps the mapping and the buffer; the buffer (which does not own
    /// the memory) is freed first on drop, then the mapping is unmapped, and tensors borrow the
    /// context, so no tensor outlives its bytes. The mapping is `PROT_READ|PROT_WRITE` private,
    /// so a stray write through a tensor faults nowhere and never alters the file. The usual
    /// mmap caveat remains: if another process truncates the file while it is mapped, touching
    /// the vanished pages raises SIGBUS.
    pub fn map_tensors_from_file(
        &self,
        file: &std::fs::File,
        placements: &[(&str, u64)],
    ) -> Result<Vec<usize>, GgmlError> {
        // SAFETY: see above; the file is only read through the mapping.
        // No swap reserved: only the few padding bytes written below ever get private copies,
        // and with the reservation the kernel's default overcommit check refuses a file bigger
        // than RAM + swap (a 38.6 GB model on a 16 GB box streaming its experts from the SSD).
        let map = unsafe { memmap2::MmapOptions::new().no_reserve_swap().map_copy(file) }
            .map_err(|e| GgmlError::Map(e.to_string()))?;
        let mut map = map;
        // Ask for readahead of the whole mapping; best effort.
        let _ = map.advise(memmap2::Advice::WillNeed);
        let len = map.len();
        let base = map.as_mut_ptr();
        // SAFETY: the pointer is page aligned (so aligned for ggml) and valid for `len` bytes
        // until `map` is dropped, which this context delays until after the buffer is freed.
        let buf = unsafe { ffi::ggml_backend_cpu_buffer_from_ptr(base.cast(), len) };
        let buf = NonNull::new(buf).ok_or(GgmlError::Alloc {
            bytes: len,
            buffer: "CPU_Mapped".into(),
        })?;
        // SAFETY: valid buffer.
        unsafe {
            ffi::ggml_backend_buffer_set_usage(
                buf.as_ptr(),
                ffi::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
            );
        }
        self.buffers.borrow_mut().push(buf);
        self.mappings.borrow_mut().push(map);
        // The mapping's last page reads as zeros past the end of the file (4 KiB, the smallest
        // page size, is a lower bound for where that page ends).
        let mapped_len = (len as u64).next_multiple_of(4096);
        let mut mapped = Vec::new();
        // Byte ranges of the mapped tensors, and the tail paddings to zero once all are known.
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let mut tails: Vec<(u64, u64)> = Vec::new();
        // SAFETY: static buffer type.
        let align =
            unsafe { ffi::ggml_backend_buft_get_alignment(ffi::ggml_backend_cpu_buffer_type()) }
                .max(1) as u64;
        for (i, &(name, offset)) in placements.iter().enumerate() {
            let Some(t) = self.tensor(name) else { continue };
            let nbytes = t.nbytes() as u64;
            let pad = mapped_tail_padding(t.ty(), t.shape()[0]) as u64;
            let aligned = offset.is_multiple_of(align) || t.ty() == super::types::I8;
            let end = offset.saturating_add(nbytes);
            if !aligned
                || t.is_allocated()
                || end > len as u64
                || end.saturating_add(pad) > mapped_len
            {
                continue;
            }
            // SAFETY: the tensor is in this context, unallocated, and addr..addr+size is inside
            // the buffer (checked above).
            let status = unsafe {
                ffi::ggml_backend_tensor_alloc(
                    buf.as_ptr(),
                    t.raw(),
                    base.add(offset as usize).cast(),
                )
            };
            if status == ffi::ggml_status_GGML_STATUS_SUCCESS {
                mapped.push(i);
                ranges.push((offset, end));
                if pad > 0 {
                    tails.push((end, end + pad));
                }
            }
        }
        for (lo, hi) in tails {
            if ranges.iter().any(|&(a, b)| a < hi && lo < b) {
                continue;
            }
            // Past the end of the file the page is zero already.
            let hi = hi.min(len as u64);
            if lo < hi {
                // SAFETY: lo..hi is inside the mapping and no tensor's bytes; the mapping is
                // private, so the zeros never reach the file.
                unsafe { std::ptr::write_bytes(base.add(lo as usize), 0, (hi - lo) as usize) };
            }
        }
        Ok(mapped)
    }

    /// Sets every byte of the buffers made by [`Self::alloc_tensors`] to `value`.
    pub fn clear_buffers(&self, value: u8) {
        for b in self.buffers.borrow().iter() {
            unsafe { ffi::ggml_backend_buffer_clear(b.as_ptr(), value) }
        }
    }

    /// A graph with room for `max_nodes` nodes, in this context's metadata memory.
    pub fn new_graph(&self, max_nodes: usize) -> Graph<'_> {
        let raw = unsafe { ffi::ggml_new_graph_custom(self.raw(), max_nodes, false) };
        Graph {
            raw: NonNull::new(raw).expect("no room for the graph in this context"),
            ctx: self.raw,
            _ctx: PhantomData,
        }
    }

    /// Gives memory to every intermediate tensor of `graph`, using `allocator`. Tensors that
    /// already have memory (weights, inputs allocated with `alloc_tensors`) are left alone.
    /// A context holds one allocator: calling this twice is an error.
    pub fn alloc_graph(
        &self,
        graph: &Graph<'_>,
        allocator: ComputeAllocator,
    ) -> Result<(), GgmlError> {
        // The intermediates' memory must belong to the context that owns them.
        if graph.ctx != self.raw {
            return Err(GgmlError::ForeignGraph);
        }
        let mut slot = self.allocator.borrow_mut();
        if slot.is_some() {
            return Err(GgmlError::GraphAlreadyAllocated);
        }
        let ok = allocator.alloc(graph);
        let buffer = allocator.buft.name();
        let buft = allocator.buft;
        *slot = Some(Alloc::Own(allocator));
        if ok {
            Ok(())
        } else {
            Err(GgmlError::Alloc {
                bytes: graph_buffer_size(buft, graph),
                buffer,
            })
        }
    }

    /// [`Self::alloc_graph`] from an allocator other graphs share: their intermediates
    /// overlap in its one buffer, so only one of them may run at a time, each with its inputs
    /// set again first. Returns whether the buffer moved (it grew, or a plan that failed since
    /// the last call that said so freed it): the graphs allocated from it before must then not
    /// run again.
    pub fn alloc_graph_shared(
        &self,
        graph: &Graph<'_>,
        allocator: &SharedAllocator,
    ) -> Result<bool, GgmlError> {
        if graph.ctx != self.raw {
            return Err(GgmlError::ForeignGraph);
        }
        let mut slot = self.allocator.borrow_mut();
        if slot.is_some() {
            return Err(GgmlError::GraphAlreadyAllocated);
        }
        let a = allocator.lock().unwrap_or_else(|e| e.into_inner());
        let before = a.buffer_size();
        let ok = a.alloc(graph);
        // The allocator plans one buffer (id 0) and only reallocates it to grow: a buffer
        // the same size did not move. (Were ggml to grow it by adding a chunk instead, the
        // size would grow too, and the earlier graphs would be dropped needlessly, not kept
        // pointing at freed memory.)
        // A failed plan may have freed the buffer, and the next one allocated it again, no
        // bigger (`ComputeAllocator::moved`): it moved all the same. Told once, by the first
        // allocation that succeeds.
        let grew = a.buffer_size() > before;
        let moved = ok && a.moved.replace(false);
        let buffer = a.buft.name();
        drop(a);
        *slot = Some(Alloc::Shared(allocator.clone()));
        if ok {
            Ok(grew || moved)
        } else {
            Err(GgmlError::Alloc { bytes: 0, buffer })
        }
    }

    /// Bytes the compute allocator of an allocated graph reserves (0 before one).
    pub fn allocator_size(&self) -> usize {
        match &*self.allocator.borrow() {
            None => 0,
            Some(Alloc::Own(a)) => a.buffer_size(),
            Some(Alloc::Shared(a)) => a.lock().unwrap_or_else(|e| e.into_inner()).buffer_size(),
        }
    }

    /// Whether this context's graph was allocated from `allocator`
    /// ([`Self::alloc_graph_shared`]).
    pub fn shares(&self, allocator: &SharedAllocator) -> bool {
        matches!(&*self.allocator.borrow(), Some(Alloc::Shared(a)) if std::sync::Arc::ptr_eq(a, allocator))
    }

    /// Ends this context and returns its compute allocator (with its grown buffer) for reuse;
    /// `None` for a shared one ([`Self::alloc_graph_shared`]).
    pub fn into_allocator(self) -> Option<ComputeAllocator> {
        match self.allocator.borrow_mut().take() {
            Some(Alloc::Own(a)) => Some(a),
            _ => None,
        }
    }

    // ---- operations (add more as model code needs them) ----

    /// `a @ b^T` in ggml terms: `a` is `[k, m]` (weights), `b` is `[k, n]`; result `[m, n]`.
    pub fn mul_mat<'a>(&'a self, a: Tensor<'a>, b: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_mul_mat(self.raw(), a.raw(), b.raw()) })
    }

    pub fn add<'a>(&'a self, a: Tensor<'a>, b: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_add(self.raw(), a.raw(), b.raw()) })
    }

    /// Element-wise product (with broadcasting of `b`).
    pub fn mul<'a>(&'a self, a: Tensor<'a>, b: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_mul(self.raw(), a.raw(), b.raw()) })
    }

    pub fn scale<'a>(&'a self, a: Tensor<'a>, s: f32) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_scale(self.raw(), a.raw(), s) })
    }

    pub fn rms_norm<'a>(&'a self, a: Tensor<'a>, eps: f32) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_rms_norm(self.raw(), a.raw(), eps) })
    }

    pub fn silu<'a>(&'a self, a: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_silu(self.raw(), a.raw()) })
    }

    /// Rows of `a` selected by the I32 tensor `ids` (embedding lookup).
    pub fn get_rows<'a>(&'a self, a: Tensor<'a>, ids: Tensor<'a>) -> Tensor<'a> {
        self.wrap(unsafe { ffi::ggml_get_rows(self.raw(), a.raw(), ids.raw()) })
    }

    /// [`Self::get_rows`] into F16 rows: a float or quantized `a` converted (dequantized) to
    /// F16 by the kernel itself, without the F32 rows `get_rows` makes and a cast after. Only
    /// for backends whose get_rows writes F16 (CUDA's does; the CPU's writes F32 only).
    pub fn get_rows_f16<'a>(&'a self, a: Tensor<'a>, ids: Tensor<'a>) -> Tensor<'a> {
        let t = self.get_rows(a, ids);
        // SAFETY: a fresh, unallocated get_rows node of this context that nothing reads yet:
        // its type and contiguous strides change before any allocation or use.
        unsafe {
            let r = t.raw();
            (*r).type_ = ffi::ggml_type_GGML_TYPE_F16;
            (*r).nb[0] = ffi::ggml_type_size((*r).type_);
            for i in 1..4 {
                (*r).nb[i] = (*r).nb[i - 1] * (*r).ne[i - 1] as usize;
            }
        }
        t
    }
}

/// [`Tensor::cuda_device`] of a raw tensor (a graph's node, after allocation).
///
/// # Safety
/// `t` is a live tensor; its `view_src` is null or a live tensor.
pub(crate) unsafe fn cuda_device_of(t: *const ffi::ggml_tensor) -> Option<usize> {
    // SAFETY: the caller's.
    let buffer = unsafe {
        let t = &*t;
        if t.buffer.is_null() && !t.view_src.is_null() {
            (*t.view_src).buffer
        } else {
            t.buffer
        }
    };
    if buffer.is_null() {
        return None;
    }
    // SAFETY: a non-null `buffer` is a live buffer; its type and device are static
    // descriptors and the device name a NUL-terminated string they own.
    let name = unsafe {
        let buft = ffi::ggml_backend_buffer_get_type(buffer);
        if buft.is_null() {
            return None;
        }
        let dev = ffi::ggml_backend_buft_get_device(buft);
        if dev.is_null() {
            return None;
        }
        let name = ffi::ggml_backend_dev_name(dev);
        if name.is_null() {
            return None;
        }
        std::ffi::CStr::from_ptr(name)
    };
    let digits = name.to_bytes().strip_prefix(b"CUDA")?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// A tensor (metadata in a [`Context`]; data in a buffer that context owns).
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    raw: NonNull<ffi::ggml_tensor>,
    _ctx: PhantomData<&'a Context>,
}

impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("name", &self.name())
            .field("type", &super::type_name(self.ty()))
            .field("shape", &self.shape())
            .finish()
    }
}

/// Where a tensor's metadata sits in its context: [`Context::tensor_at`] gets it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorSlot(NonNull<ffi::ggml_tensor>);

// SAFETY: an address only; reading through it takes `Context::tensor_at` on the owning context.
unsafe impl Send for TensorSlot {}
unsafe impl Sync for TensorSlot {}

impl<'a> Tensor<'a> {
    pub(crate) fn raw(self) -> *mut ffi::ggml_tensor {
        self.raw.as_ptr()
    }

    /// This tensor's place in its context ([`Context::tensor_at`]).
    pub fn slot(self) -> TensorSlot {
        TensorSlot(self.raw)
    }

    /// Another tensor of the same context (a source of this one, say).
    pub(super) fn with_raw(self, raw: NonNull<ffi::ggml_tensor>) -> Tensor<'a> {
        Tensor {
            raw,
            _ctx: PhantomData,
        }
    }

    pub fn ty(self) -> ffi::ggml_type {
        unsafe { (*self.raw()).type_ }
    }

    /// ggml order, trailing 1s trimmed.
    pub fn shape(self) -> Vec<i64> {
        let ne = unsafe { (*self.raw()).ne };
        let n = ne.iter().rposition(|&d| d != 1).map_or(1, |i| i + 1);
        ne[..n].to_vec()
    }

    pub fn elements(self) -> usize {
        unsafe { ffi::ggml_nelements(self.raw()) as usize }
    }

    pub fn nbytes(self) -> usize {
        unsafe { ffi::ggml_nbytes(self.raw()) }
    }

    pub fn name(self) -> String {
        unsafe { std::ffi::CStr::from_ptr((*self.raw()).name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Sets the name (truncated by ggml to 63 bytes). Returns the tensor for chaining.
    pub fn named(self, name: &str) -> Self {
        let c = std::ffi::CString::new(name).expect("tensor name with NUL");
        unsafe { ffi::ggml_set_name(self.raw(), c.as_ptr()) };
        self
    }

    fn is_allocated(self) -> bool {
        unsafe { !(*self.raw()).buffer.is_null() }
    }

    /// Copies `bytes` into the tensor's memory (host or device).
    ///
    /// Panics if the tensor has no memory yet or the length isn't exactly `nbytes()`.
    pub fn set_bytes(self, bytes: &[u8]) {
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        assert_eq!(bytes.len(), self.nbytes(), "tensor `{}` size", self.name());
        unsafe { ffi::ggml_backend_tensor_set(self.raw(), bytes.as_ptr().cast(), 0, bytes.len()) }
    }

    /// Copies `bytes` into the tensor's memory starting `offset` bytes in (host or device).
    ///
    /// Panics if the tensor has no memory yet or the range is not inside `nbytes()`.
    pub fn set_bytes_at(self, offset: usize, bytes: &[u8]) {
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.nbytes()),
            "tensor `{}`: range {offset}+{} out of bounds",
            self.name(),
            bytes.len()
        );
        unsafe {
            ffi::ggml_backend_tensor_set(self.raw(), bytes.as_ptr().cast(), offset, bytes.len())
        }
    }

    /// Copies `len` bytes of the tensor starting `offset` bytes in to `dst` starting
    /// `dst_offset` bytes in, where `dst` or the tensor lives in host memory (CPU or pinned): the
    /// other side is read or written through its buffer (a DMA for pinned memory), synchronously.
    /// Copies between two devices' memory go through a graph instead.
    ///
    /// Panics if either tensor has no memory, neither is host memory, or a range is out of
    /// bounds.
    pub fn copy_bytes_to(self, offset: usize, dst: Tensor<'_>, dst_offset: usize, len: usize) {
        assert!(
            self.is_allocated() && dst.is_allocated(),
            "tensors `{}` / `{}` have no memory yet",
            self.name(),
            dst.name()
        );
        let fits = |t: Tensor<'_>, at: usize| at.checked_add(len).is_some_and(|e| e <= t.nbytes());
        assert!(
            fits(self, offset) && fits(dst, dst_offset),
            "copy of {len} bytes from `{}`+{offset} to `{}`+{dst_offset} out of bounds",
            self.name(),
            dst.name()
        );
        // SAFETY: both tensors are allocated and the ranges are inside them (asserted); a host
        // tensor's bytes are addressable at `data`, and the caller orders this copy against any
        // graph using either tensor (as for `set_bytes` / `bytes`).
        unsafe {
            if dst.is_host() {
                let to = (*dst.raw()).data.cast::<u8>().add(dst_offset);
                ffi::ggml_backend_tensor_get(self.raw(), to.cast(), offset, len);
            } else {
                assert!(
                    self.is_host(),
                    "copy_bytes_to: neither tensor is in host memory"
                );
                let from = (*self.raw()).data.cast::<u8>().add(offset);
                ffi::ggml_backend_tensor_set(dst.raw(), from.cast(), dst_offset, len);
            }
        }
    }

    /// True if the tensor lives in a meta buffer (tensor parallelism, `super::meta`): split or
    /// mirrored over several devices, written through ggml only, in whole slices.
    pub fn is_meta(self) -> bool {
        // SAFETY: an allocated tensor's `buffer` is a live buffer; the call reads its type.
        self.is_allocated() && unsafe { ffi::ggml_backend_buffer_is_meta((*self.raw()).buffer) }
    }

    /// True if the tensor has memory in a host-visible buffer (CPU or pinned host memory).
    pub fn is_host(self) -> bool {
        // A meta buffer (tensor parallelism, `super::meta`) over host devices says it is host
        // memory, but its tensors' data are the devices' slices, not at `data`.
        // SAFETY: an allocated tensor's `buffer` is a live buffer; the calls read its type.
        self.is_allocated()
            && unsafe {
                let buf = (*self.raw()).buffer;
                ffi::ggml_backend_buffer_is_host(buf) && !ffi::ggml_backend_buffer_is_meta(buf)
            }
    }

    /// The CUDA device ordinal of the device whose buffer holds the tensor (ggml's `CUDA<n>`;
    /// spill buffers in host memory name the GPU they serve); `None` when it has no memory yet
    /// or its buffer's device is not a CUDA device (CPU, meta). A view the graph allocator has
    /// not placed yet answers for the tensor it views (its memory is that tensor's). No driver
    /// call: three ggml queries and the name.
    pub fn cuda_device(self) -> Option<usize> {
        // SAFETY: a live tensor.
        unsafe { cuda_device_of(self.raw()) }
    }

    /// The tensor's memory as a mutable byte slice, or `None` if it has no memory yet or lives
    /// in a buffer the host cannot address (device VRAM).
    ///
    /// Why this is sound: the memory belongs to the buffer the owning [`Context`] keeps until it
    /// is dropped, and the returned slice carries the context lifetime `'a` of the tensor, so
    /// the slice cannot outlive the memory. Host buffers are plain addressable bytes of exactly
    /// `nbytes()` length, starting at `tensor->data`.
    ///
    /// It is `unsafe` because `Tensor` is `Copy`, so Rust cannot see other handles to the same
    /// bytes. The caller must guarantee that, while the slice lives, nothing else reads or
    /// writes this tensor's data: no other slice from this method, no `bytes()`/`set_bytes()`,
    /// and no graph computing with it. The weight loader satisfies this because it fills
    /// tensors before handing them out, each tensor having exactly one writer.
    ///
    /// # Safety
    /// The caller upholds the exclusivity rule above.
    pub unsafe fn host_bytes_mut(&mut self) -> Option<&'a mut [u8]> {
        if !self.is_host() {
            return None;
        }
        let data = unsafe { (*self.raw()).data };
        if data.is_null() {
            return None;
        }
        // SAFETY: see above; the buffer is host memory of at least nbytes() at `data`.
        Some(unsafe { std::slice::from_raw_parts_mut(data.cast::<u8>(), self.nbytes()) })
    }

    /// Copies the tensor's contents out (host or device).
    pub fn bytes(self) -> Vec<u8> {
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        let mut out = vec![0u8; self.nbytes()];
        unsafe { ffi::ggml_backend_tensor_get(self.raw(), out.as_mut_ptr().cast(), 0, out.len()) };
        out
    }

    /// Copies the tensor's first `n` bytes out (host or device): the first rows of a matrix.
    pub fn bytes_prefix(self, n: usize) -> Vec<u8> {
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        assert!(n <= self.nbytes(), "{n} bytes of `{}`", self.name());
        let mut out = vec![0u8; n];
        unsafe { ffi::ggml_backend_tensor_get(self.raw(), out.as_mut_ptr().cast(), 0, n) };
        out
    }

    /// Copies `len` bytes of the tensor starting `offset` bytes in out (host or device).
    pub fn bytes_at(self, offset: usize, len: usize) -> Vec<u8> {
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        assert!(
            offset
                .checked_add(len)
                .is_some_and(|end| end <= self.nbytes()),
            "tensor `{}`: range {offset}+{len} out of bounds",
            self.name()
        );
        let mut out = vec![0u8; len];
        unsafe { ffi::ggml_backend_tensor_get(self.raw(), out.as_mut_ptr().cast(), offset, len) };
        out
    }

    /// For F32 tensors.
    pub fn set_f32(self, values: &[f32]) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "set_f32 on a non-F32 tensor"
        );
        self.set_bytes(as_bytes(values));
    }

    /// For F32 tensors: writes `runs` runs of `len` floats, run `i` from `values[i * src_step..]`
    /// to float `at + i * dst_step` of the tensor, in one strided copy where the buffer has one
    /// (CUDA: a `cudaMemcpy2D` on its own stream, synchronous), else one copy per run. The
    /// floats written are `values`' bits.
    ///
    /// Panics if the tensor has no memory yet or a run is out of bounds.
    pub fn set_f32_strided(
        self,
        at: usize,
        len: usize,
        runs: usize,
        dst_step: usize,
        values: &[f32],
        src_step: usize,
    ) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "set_f32_strided on a non-F32 tensor"
        );
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        if runs == 0 || len == 0 {
            return;
        }
        let end = |start: usize, step: usize| {
            step.checked_mul(runs - 1)
                .and_then(|o| o.checked_add(start))
                .and_then(|o| o.checked_add(len))
        };
        assert!(
            len <= dst_step || runs == 1,
            "tensor `{}`: overlapping runs",
            self.name()
        );
        assert!(
            end(at, dst_step).is_some_and(|e| e * 4 <= self.nbytes()),
            "tensor `{}`: strided write out of bounds",
            self.name()
        );
        assert!(
            end(0, src_step).is_some_and(|e| e <= values.len()),
            "set_f32_strided: runs past the values"
        );
        // SAFETY: an allocated tensor; every run is inside it and inside `values` (checked
        // above), which the copy reads before it returns.
        unsafe {
            ffi::ggml_backend_tensor_set_2d(
                self.raw(),
                values.as_ptr().cast(),
                at * 4,
                len * 4,
                runs,
                dst_step * 4,
                src_step * 4,
            )
        }
    }

    /// For F32 tensors.
    pub fn to_f32(self) -> Vec<f32> {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "to_f32 on a non-F32 tensor"
        );
        assert!(
            self.is_allocated(),
            "tensor `{}` has no memory yet",
            self.name()
        );
        // Straight into the result: a step's captured rows run to hundreds of MB.
        let mut out = vec![0f32; self.nbytes() / 4];
        unsafe {
            ffi::ggml_backend_tensor_get(self.raw(), out.as_mut_ptr().cast(), 0, out.len() * 4)
        };
        out
    }

    /// For F32 tensors: like [`Self::to_f32`], but the bytes land in host tensor `via` first
    /// (pinned memory: one direct DMA, where reading into pageable memory crawls through the
    /// driver's bounce buffers).
    pub fn to_f32_via(self, via: Tensor<'_>) -> Vec<f32> {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "to_f32_via on a non-F32 tensor"
        );
        assert!(
            self.is_allocated() && via.is_allocated() && via.is_host(),
            "to_f32_via needs allocated tensors and a host one to read through"
        );
        let n = self.nbytes();
        assert!(
            via.nbytes() >= n,
            "to_f32_via: `{}` is too small",
            via.name()
        );
        // SAFETY: `via` is allocated host memory of at least `n` bytes, which the read fills
        // before the slice is taken; any bytes are valid f32s.
        unsafe {
            let data = (*via.raw()).data;
            ffi::ggml_backend_tensor_get(self.raw(), data, 0, n);
            std::slice::from_raw_parts(data.cast::<f32>(), n / 4).to_vec()
        }
    }

    /// For I32 tensors: like [`Self::to_i32`], through host tensor `via` (see
    /// [`Self::to_f32_via`]). A step's argmaxes, like its captured rows.
    pub fn to_i32_via(self, via: Tensor<'_>) -> Vec<i32> {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_I32,
            "to_i32_via on a non-I32 tensor"
        );
        assert!(
            self.is_allocated() && via.is_allocated() && via.is_host(),
            "to_i32_via needs allocated tensors and a host one to read through"
        );
        let n = self.nbytes();
        assert!(
            via.nbytes() >= n,
            "to_i32_via: `{}` is too small",
            via.name()
        );
        // SAFETY: `via` is allocated host memory of at least `n` bytes (aligned for its
        // buffer), which the read fills before the slice is taken; any bytes are valid i32s.
        unsafe {
            let data = (*via.raw()).data;
            if n > 0 {
                ffi::ggml_backend_tensor_get(self.raw(), data, 0, n);
            }
            std::slice::from_raw_parts(data.cast::<i32>(), n / 4).to_vec()
        }
    }

    /// [`Self::f32_range`] through host tensor `via` (pinned memory, room for `n` F32s): one DMA
    /// into memory the device can always write, then a copy out on the CPU. A fresh vector's
    /// pages are often not mapped yet, and on a GB10 (ATS) a copy into them faults page by
    /// page on the GPU: a 1 MB logits row then took 3-20 ms instead of ~20 µs (#1176).
    pub fn f32_range_via(self, via: Tensor<'_>, start: usize, n: usize) -> Vec<f32> {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "f32_range_via on a non-F32 tensor"
        );
        assert!(
            start
                .checked_add(n)
                .and_then(|e| e.checked_mul(4))
                .is_some_and(|b| b <= self.nbytes()),
            "f32_range_via out of bounds"
        );
        assert!(
            self.is_allocated()
                && via.is_allocated()
                && via.is_host()
                && n.checked_mul(4).is_some_and(|b| via.nbytes() >= b),
            "f32_range_via needs allocated tensors and a big enough host one to read through"
        );
        assert!(
            // SAFETY: `via` is a live tensor; only its data address is read.
            unsafe { (*via.raw()).data }.cast::<f32>().is_aligned(),
            "f32_range_via needs an F32-aligned host tensor to read through"
        );
        // SAFETY: `via` is allocated host memory of at least `n * 4` bytes (aligned for its
        // buffer), which the read fills before the slice is taken; any bytes are valid f32s.
        unsafe {
            let data = (*via.raw()).data;
            if n > 0 {
                ffi::ggml_backend_tensor_get(self.raw(), data, start * 4, n * 4);
            }
            std::slice::from_raw_parts(data.cast::<f32>(), n).to_vec()
        }
    }

    /// [`Self::f32_range_via`] without the copy out: `f` gets the `n` F32s where they landed in
    /// host tensor `via` (one DMA for a whole span of rows that are then used in place).
    ///
    /// # Safety
    ///
    /// Nothing may write `via`'s memory while `f` runs (not `f` itself through a copy of `via`,
    /// and not another thread): `f` holds a shared slice of it.
    pub unsafe fn with_f32_range_via<R>(
        self,
        via: Tensor<'_>,
        start: usize,
        n: usize,
        f: impl FnOnce(&[f32]) -> R,
    ) -> R {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "with_f32_range_via on a non-F32 tensor"
        );
        assert!(
            start
                .checked_add(n)
                .and_then(|e| e.checked_mul(4))
                .is_some_and(|b| b <= self.nbytes()),
            "with_f32_range_via out of bounds"
        );
        assert!(
            self.is_allocated()
                && via.is_allocated()
                && via.is_host()
                && n.checked_mul(4).is_some_and(|b| via.nbytes() >= b),
            "with_f32_range_via needs allocated tensors and a big enough host one to read through"
        );
        assert!(
            // SAFETY: `via` is a live tensor; only its data address is read.
            unsafe { (*via.raw()).data }.cast::<f32>().is_aligned(),
            "with_f32_range_via needs an F32-aligned host tensor to read through"
        );
        // SAFETY: `via` is allocated host memory of at least `n * 4` bytes (aligned for its
        // buffer, checked above), which the read fills before the slice is taken and which the
        // caller keeps unwritten while `f` runs; any bytes are valid f32s.
        unsafe {
            let data = (*via.raw()).data;
            if n > 0 {
                ffi::ggml_backend_tensor_get(self.raw(), data, start * 4, n * 4);
            }
            f(std::slice::from_raw_parts(data.cast::<f32>(), n))
        }
    }

    /// For F32 tensors: the DMA half of [`Self::to_f32_via`] only: the bytes land in host tensor
    /// `via` (pinned memory), which the caller then copies out (returns `via`'s address and the
    /// byte count).
    pub fn read_via(self, via: Tensor<'_>) -> (usize, usize) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "read_via on a non-F32 tensor"
        );
        assert!(
            self.is_allocated() && via.is_allocated() && via.is_host(),
            "read_via needs allocated tensors and a host one to read through"
        );
        let n = self.nbytes();
        assert!(via.nbytes() >= n, "read_via: `{}` is too small", via.name());
        // SAFETY: `via` is allocated host memory of at least `n` bytes.
        unsafe {
            let data = (*via.raw()).data;
            ffi::ggml_backend_tensor_get(self.raw(), data, 0, n);
            (data as usize, n)
        }
    }

    /// [`Self::read_via`] of the tensor's bytes from `offset` on only: they land at the start
    /// of `via` (returns `via`'s address and the byte count read).
    pub fn read_tail_via(self, via: Tensor<'_>, offset: usize) -> (usize, usize) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "read_tail_via on a non-F32 tensor"
        );
        assert!(
            self.is_allocated() && via.is_allocated() && via.is_host(),
            "read_tail_via needs allocated tensors and a host one to read through"
        );
        let n = self.nbytes();
        assert!(offset <= n, "read_tail_via: offset past the tensor");
        let n = n - offset;
        assert!(
            via.nbytes() >= n,
            "read_tail_via: `{}` is too small",
            via.name()
        );
        // SAFETY: `via` is allocated host memory of at least `n` bytes; the read stays within
        // the tensor (`offset + n` is its size).
        unsafe {
            let data = (*via.raw()).data;
            if n > 0 {
                ffi::ggml_backend_tensor_get(self.raw(), data, offset, n);
            }
            (data as usize, n)
        }
    }

    /// For F32 tensors: like [`Self::set_f32`], through host tensor `via` (see
    /// [`Self::to_f32_via`]).
    pub fn set_f32_via(self, values: &[f32], via: Tensor<'_>) {
        assert_eq!(
            std::mem::size_of_val(values),
            self.nbytes(),
            "tensor `{}` size",
            self.name()
        );
        self.fill_f32_via(via, |dst| dst.copy_from_slice(values));
    }

    /// For F32 tensors: sets all of the tensor through host tensor `via` (see
    /// [`Self::to_f32_via`]), whose first floats (as many as the tensor's) `fill` writes first.
    pub fn fill_f32_via(self, via: Tensor<'_>, fill: impl FnOnce(&mut [f32])) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_F32,
            "set_f32_via on a non-F32 tensor"
        );
        assert!(
            self.is_allocated() && via.is_allocated() && via.is_host(),
            "set_f32_via needs allocated tensors and a host one to write through"
        );
        let n = self.nbytes();
        assert!(
            via.nbytes() >= n,
            "set_f32_via: `{}` is too small",
            via.name()
        );
        // SAFETY: `via` is allocated host memory of at least `n` bytes, which nothing else
        // references while the slice lives; any bytes are valid f32s.
        unsafe {
            let data = (*via.raw()).data;
            fill(std::slice::from_raw_parts_mut(data.cast::<f32>(), n / 4));
            ffi::ggml_backend_tensor_set(self.raw(), data, 0, n);
        }
    }

    /// For I32 tensors.
    pub fn set_i32(self, values: &[i32]) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_I32,
            "set_i32 on a non-I32 tensor"
        );
        self.set_bytes(as_bytes(values));
    }

    /// For I32 tensors: writes `values` from element `start` on, leaving the rest alone.
    pub fn set_i32_at(self, start: usize, values: &[i32]) {
        assert_eq!(
            self.ty(),
            ffi::ggml_type_GGML_TYPE_I32,
            "set_i32_at on a non-I32 tensor"
        );
        self.set_bytes_at(start * 4, as_bytes(values));
    }
}

/// The bytes of 4-byte plain values (`f32`, `i32`) in memory order.
fn as_bytes<T: Copy>(values: &[T]) -> &[u8] {
    const { assert!(std::mem::size_of::<T>() == 4) };
    // SAFETY: the slice's memory, read as bytes; any byte is a valid u8.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// A computation graph.
pub struct Graph<'a> {
    raw: NonNull<ffi::ggml_cgraph>,
    /// The context the graph (and its intermediates) were created in.
    ctx: NonNull<ffi::ggml_context>,
    _ctx: PhantomData<&'a Context>,
}

impl<'a> Graph<'a> {
    pub(crate) fn raw(&self) -> *mut ffi::ggml_cgraph {
        self.raw.as_ptr()
    }

    /// The context the graph's nodes are made in.
    pub(super) fn ctx_raw(&self) -> *mut ffi::ggml_context {
        self.ctx.as_ptr()
    }

    /// Adds `t` and everything it depends on.
    pub fn expand(&mut self, t: Tensor<'a>) {
        unsafe { ffi::ggml_build_forward_expand(self.raw(), t.raw()) }
    }

    pub fn nodes(&self) -> usize {
        unsafe { ffi::ggml_graph_n_nodes(self.raw()) as usize }
    }

    /// Moves the nodes from index `from` on (the last ones added) to just after `anchor`, a
    /// node ahead of them, the others keeping their order. Every source of a moved node that is
    /// a node must be `anchor` or ahead of it (checked).
    pub fn move_after(&mut self, anchor: Tensor<'a>, from: usize) {
        let n = self.nodes();
        assert!(from <= n, "move_after: from {from} past {n} nodes");
        // SAFETY: the graph's node array holds `n` valid tensor pointers.
        let nodes = unsafe { std::slice::from_raw_parts_mut(ffi::ggml_graph_nodes(self.raw()), n) };
        let at = nodes[..from]
            .iter()
            .position(|&t| t == anchor.raw())
            .expect("move_after: the anchor is not a node ahead of the moved ones");
        let between: std::collections::HashSet<_> = nodes[at + 1..from].iter().copied().collect();
        for &t in &nodes[from..] {
            // SAFETY: a node of the graph; `src` entries are null or tensors.
            for s in unsafe { (*t).src } {
                assert!(
                    !between.contains(&s),
                    "move_after: a moved node reads a node between the anchor and it"
                );
            }
        }
        nodes[at + 1..].rotate_right(n - from);
    }
}

/// A graph kept together with the context it was built in (and that context's compute
/// allocator), to run it again with new input values instead of rebuilding and re-planning it.
/// Every run then sees the same tensors at the same addresses, which is what lets the CUDA
/// backend replay the graph as a captured CUDA graph.
pub struct KeptGraph {
    /// Its `--meta-co-init` registry entry: first, so it is dropped before the context.
    _co_init: super::co_init::Registration,
    graph: NonNull<ffi::ggml_cgraph>,
    tensors: Vec<NonNull<ffi::ggml_tensor>>,
    /// Unique among kept graphs (a dropped graph's address may be reused, its serial not).
    serial: u64,
    /// The buffers its nodes and their sources live in (what a compute of it rebuilds over),
    /// and those holding its own per-device tensors: intermediates, inputs and views.
    used: Vec<usize>,
    resident: Vec<usize>,
    /// Owns the graph and tensor metadata above and the intermediates' memory.
    ctx: Context,
    /// What a run of the graph must read of the weights ([`Self::set_model_bytes`]).
    model_bytes: super::model_bytes::GraphBytes,
    /// Its stage-graph cache entry between unchanged runs ([`Self::kept_run`]).
    stage: super::stage_graph::kept_words::KeptSlot,
    /// Its entry in the input check across graphs, while it is kept (`--audit-graph-inputs`).
    _audit: super::input_audit::Registration,
}

// SAFETY: like Context, the whole bundle may move to another thread.
unsafe impl Send for KeptGraph {}

/// The buffers of `graph`'s nodes and sources (`used`) and of the tensors whose per-device
/// copies a meta buffer makes per graph (`resident`): every node (an intermediate or a view),
/// and every source that is an input (`kept`, or flagged) or a view. Static leaves (weights,
/// caches) are used but not resident.
fn graph_buffers(
    graph: *mut ffi::ggml_cgraph,
    kept: &[NonNull<ffi::ggml_tensor>],
) -> (Vec<usize>, Vec<usize>) {
    let (mut used, mut resident) = (Vec::new(), Vec::new());
    let buf = |t: *mut ffi::ggml_tensor| -> usize {
        // SAFETY: tensors of a live graph; a view's memory is its source's buffer.
        unsafe {
            let b = (*t).buffer;
            if b.is_null() && !(*t).view_src.is_null() {
                (*(*t).view_src).buffer as usize
            } else {
                b as usize
            }
        }
    };
    let input = ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_INPUT as i32;
    // SAFETY: the graph and its tensors are live (the caller keeps them); srcs may be null.
    unsafe {
        for i in 0..ffi::ggml_graph_n_nodes(graph) {
            let node = ffi::ggml_graph_node(graph, i);
            used.push(buf(node));
            resident.push(buf(node));
            for &src in &(*node).src {
                if src.is_null() {
                    continue;
                }
                used.push(buf(src));
                if (*src).flags & input != 0 || !(*src).view_src.is_null() || (*src).op != 0 {
                    resident.push(buf(src));
                }
            }
        }
    }
    resident.extend(kept.iter().map(|t| buf(t.as_ptr())));
    for v in [&mut used, &mut resident] {
        v.retain(|&b| b != 0);
        v.sort_unstable();
        v.dedup();
    }
    (used, resident)
}

/// What [`KeptGraph::new`] keeps of a graph, without borrowing its context (so the context
/// can then move into the [`KeptGraph`]).
pub struct KeptParts {
    graph: NonNull<ffi::ggml_cgraph>,
    ctx: NonNull<ffi::ggml_context>,
    tensors: Vec<NonNull<ffi::ggml_tensor>>,
}

impl KeptParts {
    /// `graph` and `tensors` (the inputs to refill and outputs to read, addressed by index
    /// later), all of one context.
    pub fn new(graph: &Graph<'_>, tensors: &[Tensor<'_>]) -> Self {
        Self {
            graph: graph.raw,
            ctx: graph.ctx,
            tensors: tensors.iter().map(|t| t.raw).collect(),
        }
    }
}

impl KeptGraph {
    /// Keeps the graph of `parts`, built and allocated ([`Context::alloc_graph`]) in `ctx`.
    ///
    /// # Safety
    /// The tensors of `parts` must belong to `ctx`. The graph also references tensors of other
    /// contexts (weights, caches) that the borrow checker no longer tracks once `ctx` moves in
    /// here: the caller must keep them alive, at the same memory, for as long as it runs this
    /// graph.
    pub unsafe fn new(ctx: Context, parts: KeptParts) -> Self {
        assert_eq!(parts.ctx, ctx.raw, "the graph belongs to another context");
        assert!(
            ctx.allocator.borrow().is_some(),
            "keep a graph only after allocating it"
        );
        static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let (used, resident) = graph_buffers(parts.graph.as_ptr(), &parts.tensors);
        let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut audit = super::input_audit::Registration::default();
        if super::input_audit::enabled() {
            let listed: Vec<_> = parts.tensors.iter().map(|t| t.as_ptr()).collect();
            // SAFETY: an allocated graph (asserted above) of live tensors, the caller's
            // contract; the listed tensors are what its runs fill.
            unsafe {
                super::input_audit::check(parts.graph.as_ptr(), &listed);
                audit = super::input_audit::register(serial, parts.graph.as_ptr(), &listed);
            }
        }
        super::stage_graph::stats::count_build();
        let co_init =
            super::co_init::Registration::new(serial, parts.graph, &parts.tensors, &resident);
        Self {
            _co_init: co_init,
            graph: parts.graph,
            tensors: parts.tensors,
            serial,
            used,
            resident,
            ctx,
            model_bytes: Default::default(),
            stage: Default::default(),
            _audit: audit,
        }
    }

    /// Counts the weight bytes a run of the graph reads ([`super::model_bytes::count`]), with
    /// `is_weight` saying which leaf tensors are weights.
    pub fn set_model_bytes(&mut self, is_weight: &dyn Fn(*const ffi::ggml_tensor) -> bool) {
        // SAFETY: the kept graph and its tensors live as long as self.
        self.model_bytes = unsafe { super::model_bytes::count(self.graph.as_ptr(), is_weight) };
    }

    /// See [`Self::set_model_bytes`] (zero until it is called).
    pub fn model_bytes(&self) -> &super::model_bytes::GraphBytes {
        &self.model_bytes
    }

    /// Marks the graph as the MTP head's, for `--stage-graph-stats`' split of the counts.
    pub fn mark_mtp(&self) {
        self.stage
            .mtp
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// See the field.
    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// Whether this graph's intermediates live in a shared compute buffer that a failed plan
    /// has since freed ([`ComputeAllocator::poisoned`]): a run would read memory that is
    /// gone, and the caller must rebuild the graph instead. A graph with an allocator of its
    /// own is never stale that way: the allocator moved into the kept graph with it, and no
    /// other plan runs over it.
    pub fn allocator_poisoned(&self) -> bool {
        match &*self.ctx.allocator.borrow() {
            Some(Alloc::Shared(a)) => a.lock().unwrap_or_else(|e| e.into_inner()).poisoned(),
            _ => false,
        }
    }

    /// The graph as a run of it sees it: its serial and its stage-graph slot
    /// ([`super::stage_graph::kept_words::KeptSlot`]).
    pub(crate) fn kept_run(&self) -> super::stage_graph::kept_words::KeptRun<'_> {
        super::stage_graph::kept_words::KeptRun {
            serial: self.serial,
            slot: &self.stage,
        }
    }

    /// The buffers a compute of this graph uses (sorted, as addresses).
    pub fn used_buffers(&self) -> &[usize] {
        &self.used
    }

    /// The buffers holding this graph's own per-device tensors on a meta backend:
    /// intermediates, inputs and views (sorted, as addresses).
    pub fn resident_buffers(&self) -> &[usize] {
        &self.resident
    }

    pub fn graph(&self) -> Graph<'_> {
        Graph {
            raw: self.graph,
            ctx: self.ctx.raw,
            _ctx: PhantomData,
        }
    }

    /// The `i`th tensor given to [`Self::new`].
    pub fn tensor(&self, i: usize) -> Tensor<'_> {
        Tensor {
            raw: self.tensors[i],
            _ctx: PhantomData,
        }
    }

    /// Whether the graph was allocated from `allocator` ([`Context::alloc_graph_shared`]).
    pub fn shares(&self, allocator: &SharedAllocator) -> bool {
        self.ctx.shares(allocator)
    }

    /// Ends the graph and returns its compute allocator for reuse.
    pub fn into_allocator(self) -> Option<ComputeAllocator> {
        self.ctx.into_allocator()
    }

    /// Initializes the graph's tensors in their buffers once more (same memory): its inputs, its
    /// ops' results and every view, sources first. A meta backend (tensor parallelism) keeps
    /// the per-device tensors of a graph's intermediates and views only until it computes
    /// another graph, so a kept graph needs this before it runs again after another one.
    /// Static tensors (weights, caches: leaves that are not inputs) keep theirs.
    pub fn reinit(&self) -> Result<(), GgmlError> {
        self.reinit_where(|_| true).map(|_| ())
    }

    /// [`Self::reinit`] of the tensors whose per-device copies a meta buffer `stale` (by
    /// address) may have dropped, and of every node that reads one of them (its per-device
    /// copy points at its sources' copies). A buffer where anything is initialized again is
    /// initialized again whole: a meta buffer files new per-device copies in its current
    /// container and drops the other one at the next rebuild, so the graph's copies in one
    /// buffer must all be new together. A graph whose own compute buffer is intact
    /// re-initializes only its tensors in the others (its cache writes, say).
    /// Returns how many tensors it initialized again.
    pub fn reinit_where(&self, stale: impl Fn(usize) -> bool) -> Result<usize, GgmlError> {
        // SAFETY: the graph and its tensors live as long as `self` (its context).
        unsafe { Self::reinit_raw(self.graph, &self.tensors, &self.resident, stale) }
            .map(|(n, _)| n)
    }

    /// [`Self::reinit_where`], also returning the buffers it initialized again whole.
    pub(crate) fn reinit_where_buffers(
        &self,
        stale: impl Fn(usize) -> bool,
    ) -> Result<(usize, Vec<usize>), GgmlError> {
        // SAFETY: as in `reinit_where`.
        unsafe { Self::reinit_raw(self.graph, &self.tensors, &self.resident, stale) }
    }

    /// [`Self::reinit_where`] of a kept graph by its parts (`--meta-co-init`'s registry,
    /// [`super::co_init`]). Returns how many tensors it initialized and the buffers it
    /// initialized again whole.
    ///
    /// # Safety
    /// `graph` is a live kept graph whose kept tensors are `tensors` and resident buffers
    /// `resident`, not running on another thread.
    pub(crate) unsafe fn reinit_raw(
        graph: NonNull<ffi::ggml_cgraph>,
        tensors: &[NonNull<ffi::ggml_tensor>],
        resident: &[usize],
        stale: impl Fn(usize) -> bool,
    ) -> Result<(usize, Vec<usize>), GgmlError> {
        let g = graph.as_ptr();
        // SAFETY: the graph and its tensors are live (the caller's); every node
        // and src pointer ggml returns is a tensor of that graph, null-checked where it may be
        // null (a missing src, an unallocated tensor's buffer). Re-initializing a tensor in its
        // own meta buffer only rebuilds the per-device views of the same memory.
        unsafe {
            let count = std::cell::Cell::new(0usize);
            let init = |t: *mut ffi::ggml_tensor| -> Result<(), GgmlError> {
                let buf = (*t).buffer;
                if buf.is_null() || !ffi::ggml_backend_buffer_is_meta(buf) {
                    return Ok(());
                }
                count.set(count.get() + 1);
                // Views too: the meta buffer derives a view's per-device tensors from its source's.
                let status = ffi::ggml_backend_buffer_init_tensor(buf, t);
                if status == ffi::ggml_status_GGML_STATUS_SUCCESS {
                    Ok(())
                } else {
                    Err(GgmlError::Compute(status))
                }
            };
            // The buffers to redo whole: the stale ones, and those holding a node that reads a
            // tensor redone, until nothing changes.
            let mut redo: std::collections::HashSet<usize> =
                resident.iter().copied().filter(|&b| stale(b)).collect();
            loop {
                let before = redo.len();
                let mut marked = std::collections::HashSet::new();
                for i in 0..ffi::ggml_graph_n_nodes(g) {
                    let node = ffi::ggml_graph_node(g, i);
                    // A static leaf (weights, a cache) keeps its per-device copies for good.
                    let per_graph = |t: *mut ffi::ggml_tensor| {
                        (*t).op != 0
                            || !(*t).view_src.is_null()
                            || (*t).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_INPUT as i32 != 0
                    };
                    let reads = (*node).src.iter().any(|&src| {
                        !src.is_null()
                            && (marked.contains(&(src as usize))
                                || (per_graph(src) && redo.contains(&((*src).buffer as usize))))
                    });
                    if reads || redo.contains(&((*node).buffer as usize)) {
                        marked.insert(node as usize);
                        redo.insert((*node).buffer as usize);
                    }
                }
                if redo.len() == before {
                    break;
                }
            }
            let in_stale = |t: *mut ffi::ggml_tensor| redo.contains(&((*t).buffer as usize));
            let input = |t: *mut ffi::ggml_tensor| {
                (*t).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_INPUT as i32 != 0
            };
            // Initialized again: read by a node, it is initialized again too.
            let mut redone = std::collections::HashSet::new();
            // The kept tensors first: inputs no node reads still get filled.
            for t in tensors {
                let t = t.as_ptr();
                if input(t) && in_stale(t) && redone.insert(t as usize) {
                    init(t)?;
                }
            }
            for i in 0..ffi::ggml_graph_n_nodes(g) {
                let node = ffi::ggml_graph_node(g, i);
                let mut reads_redone = false;
                // The inputs (leaves) a node reads, before it.
                for &src in &(*node).src {
                    if src.is_null() {
                        continue;
                    }
                    if input(src) && in_stale(src) && redone.insert(src as usize) {
                        init(src)?;
                    }
                    reads_redone |= redone.contains(&(src as usize));
                }
                if (reads_redone || in_stale(node)) && redone.insert(node as usize) {
                    init(node)?;
                }
            }
            Ok((count.get(), redo.into_iter().collect()))
        }
    }

    /// The graph's identity, for telling kept graphs apart.
    pub fn id(&self) -> usize {
        self.graph.as_ptr() as usize
    }

    /// Bytes its compute allocator reserves.
    pub fn allocator_size(&self) -> usize {
        self.ctx.allocator_size()
    }
}

/// Plans and holds the memory for a graph's intermediate tensors. Its buffer grows to the
/// largest graph it has seen and is reused, so keep one per backend across steps.
/// A compute allocator several kept graphs allocate from ([`Context::alloc_graph_shared`]).
pub type SharedAllocator = std::sync::Arc<std::sync::Mutex<ComputeAllocator>>;

/// A context's compute allocator: its own, or one it shares.
enum Alloc {
    Own(ComputeAllocator),
    // Held to keep the shared buffer alive while the graph is.
    Shared(#[allow(dead_code)] SharedAllocator),
}

pub struct ComputeAllocator {
    raw: NonNull<ffi::ggml_gallocr>,
    buft: BufferType,
    /// Plan every graph afresh ([`set_fresh_plans`]).
    fresh: bool,
    /// A relayout taken on every graph (tests); `None`: `post_alloc`'s, on CUDA graphs.
    relayout: Option<super::post_alloc::Relayout>,
    /// A plan failed since [`Context::alloc_graph_shared`] last said the buffer moved: ggml
    /// frees the buffer it could not grow, so the next plan allocates another, which may be
    /// no bigger than the old one.
    moved: std::cell::Cell<bool>,
    /// The last plan failed: ggml keeps that plan but not its buffer, so the next graph is
    /// planned afresh ([`Self::plan`]).
    failed: std::cell::Cell<bool>,
    /// Where graphs a relayout rewrites are planned as built, out of this allocator's buffer
    /// ([`Self::headroom`]'s; [`Shadow`]).
    shadow: Option<Shadow>,
    /// The buffer type it was made for (`buft` before any padding).
    base: BufferType,
}

/// A second graph allocator, over address space only ([`super::unbacked`]), that plans a
/// [`ComputeAllocator`]'s graphs as built where a relayout rewrites them (#1183). ggml's
/// buffers only grow: planned in the allocator's own buffer, the plan as built sized it
/// whenever it peaked above the plan as rewritten (6,982 vs 5,542 MiB for a 16,384-token
/// Qwen3.8-Flash-Next prompt step), though the graph runs as rewritten. The shadow lays the
/// graph out where the allocator would have, so the rewrite reads the same layout:
///
/// - ggml plans a graph from the previous graph's plan when it fits (unless fresh), so the
///   shadow plans what the allocator plans, in the same order: the graph as built (in the
///   allocator only where it runs so: not rewritten), then the graph as rewritten, afresh in
///   both. Their last plans are the same then, and so the next graph's layout as built.
/// - Where they may differ (the shadow did not plan a graph the allocator did: one no
///   relayout takes, or a rewrite undone, or a shadow plan failed), it is out of step
///   ([`Self::synced`] false) and the allocator plans as built in its own buffer, as without a
///   shadow, until the next graph as rewritten puts both in step again.
///
/// The graph runs in the allocator's buffer, which grows when a layout it runs in needs more:
/// a plan as rewritten does, and a rewrite undone runs as built in a buffer grown to its offsets
/// ([`ComputeAllocator::as_built`]) or planned afresh ([`ComputeAllocator::plan`]).
struct Shadow {
    raw: NonNull<ffi::ggml_gallocr>,
    /// The shadow's last plan is the allocator's: it plans the next graph as built the same.
    synced: std::cell::Cell<bool>,
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // SAFETY: the shadow's own allocator; its buffers' tensors are unplanned again.
        unsafe { ffi::ggml_gallocr_free(self.raw.as_ptr()) }
    }
}

impl Shadow {
    /// A shadow for an allocator of `buft`; `None` if ggml cannot make one.
    fn new(buft: BufferType) -> Option<Self> {
        // SAFETY: a live buffer type.
        let raw = unsafe { ffi::ggml_gallocr_new(super::unbacked::over(buft.raw())) };
        Some(Self {
            raw: NonNull::new(raw)?,
            synced: std::cell::Cell::new(true),
        })
    }

    /// Plans `raw` as [`ComputeAllocator::plan`] does (`fresh`: the allocator's, after a failed
    /// plan too) and gives its tensors addresses in the shadow's buffer. A failed plan puts the
    /// shadow out of step.
    ///
    /// # Safety
    /// A live graph none of whose unplanned tensors has memory yet.
    unsafe fn plan(&self, raw: *mut ffi::ggml_cgraph, fresh: bool) -> bool {
        // SAFETY: the caller's; as in `ComputeAllocator::plan`, a plan whose leaf slots do
        // not fit the graph's leaves is made afresh (#1375).
        let fresh = fresh || unsafe { stale_leafs(self.raw, raw) };
        // SAFETY: the caller's; as in `ComputeAllocator::plan`.
        let ok = unsafe {
            (!fresh || ffi::ggml_gallocr_reserve(self.raw.as_ptr(), raw))
                && ffi::ggml_gallocr_alloc_graph(self.raw.as_ptr(), raw)
        };
        if !ok {
            self.synced.set(false);
        }
        ok
    }

    /// Plans `raw` afresh without giving its tensors addresses, as the allocator plans it
    /// next: in step with the allocator again if that worked.
    ///
    /// # Safety
    /// As [`Self::plan`].
    unsafe fn plan_afresh(&self, raw: *mut ffi::ggml_cgraph) {
        // SAFETY: the caller's; reserving plans the graph without touching its tensors.
        let ok = unsafe { ffi::ggml_gallocr_reserve(self.raw.as_ptr(), raw) };
        self.synced.set(ok);
    }

    /// Bytes the shadow's plans need ([`ComputeAllocator::buffer_size`] of the shadow).
    fn buffer_size(&self) -> usize {
        // SAFETY: the shadow's own allocator.
        unsafe { ffi::ggml_gallocr_get_buffer_size(self.raw.as_ptr(), 0) }
    }
}

/// Whether ggml would keep its plan for `graph` and give a leaf a slot it does not fit
/// ([`super::leaf_plan::misfit`], logged): then the graph is planned afresh.
///
/// # Safety
/// A live allocator and graph.
unsafe fn stale_leafs(galloc: NonNull<ffi::ggml_gallocr>, graph: *mut ffi::ggml_cgraph) -> bool {
    // SAFETY: the caller's.
    let misfit = unsafe { super::leaf_plan::misfit(galloc.as_ptr(), graph) };
    if let Some(m) = &misfit {
        tracing::debug!(
            leaf = m.leaf,
            name = m.name,
            bytes = m.bytes,
            slot = ?m.slot,
            "a graph's leaf does not fit the plan ggml would reuse: planned afresh"
        );
    }
    misfit.is_some()
}

/// The tensors of `graph` an allocation gives memory: its nodes, their sources and its leafs
/// without memory yet (views too: they get their source's).
///
/// # Safety
/// A live graph.
unsafe fn unplanned(graph: *mut ffi::ggml_cgraph) -> Vec<*mut ffi::ggml_tensor> {
    // SAFETY: the caller's; nodes, their sources and leafs are valid tensors.
    unsafe {
        let n = ffi::ggml_graph_n_nodes(graph) as usize;
        let nodes = std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph), n);
        let mut out = Vec::with_capacity(4 * n);
        let bare = |t: *mut ffi::ggml_tensor| (*t).data.is_null() && (*t).buffer.is_null();
        for &t in nodes.iter().chain(super::graph_uid::leafs(graph)) {
            if bare(t) {
                out.push(t);
            }
            out.extend(
                (*t).src
                    .iter()
                    .copied()
                    .filter(|&s| !s.is_null() && bare(s)),
            );
        }
        out
    }
}

/// Where an allocation put a graph's tensors ([`unplanned`]), to give them that memory again
/// ([`ComputeAllocator::as_built`]).
struct Placement {
    /// Each tensor and where it was (a tensor may be listed more than once).
    at: Vec<(*mut ffi::ggml_tensor, Placed)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Placed {
    /// At this offset into this buffer.
    At(ffi::ggml_backend_buffer_t, usize),
    /// A view of memory placed so (its source's, at its offset).
    View,
    /// No memory (a view of a tensor ggml's backends did not allocate).
    Bare,
}

impl Placement {
    /// Where `tensors` are now.
    ///
    /// # Safety
    /// Valid tensors.
    unsafe fn of(tensors: &[*mut ffi::ggml_tensor]) -> Self {
        let mut base = (std::ptr::null_mut(), 0usize);
        let at = tensors
            .iter()
            .map(|&t| {
                // SAFETY: the caller's; a tensor with a buffer is in its memory.
                unsafe { (t, Self::placed(t, &mut base)) }
            })
            .collect();
        Self { at }
    }

    /// Where `t` is; `base`: the last buffer looked at and its base address.
    ///
    /// # Safety
    /// A valid tensor.
    unsafe fn placed(
        t: *mut ffi::ggml_tensor,
        base: &mut (ffi::ggml_backend_buffer_t, usize),
    ) -> Placed {
        // SAFETY: the caller's.
        unsafe {
            let b = (*t).buffer;
            if b.is_null() {
                Placed::Bare
            } else if !(*t).view_src.is_null() {
                Placed::View
            } else {
                if base.0 != b {
                    *base = (b, ffi::ggml_backend_buffer_get_base(b) as usize);
                }
                Placed::At(b, (*t).data as usize - base.1)
            }
        }
    }

    /// Whether the tensors are where they were: each at its offset, the tensors of one buffer
    /// then in one buffer, and those of different buffers in different ones.
    ///
    /// # Safety
    /// The tensors are valid.
    unsafe fn is_current(&self) -> bool {
        let mut base = (std::ptr::null_mut(), 0usize);
        let mut buffers: Vec<(ffi::ggml_backend_buffer_t, ffi::ggml_backend_buffer_t)> = Vec::new();
        self.at.iter().all(|&(t, was)| {
            // SAFETY: the caller's.
            let now = unsafe { Self::placed(t, &mut base) };
            match (was, now) {
                (Placed::At(b0, o0), Placed::At(b1, o1)) => {
                    o0 == o1
                        && match buffers.iter().find(|&&(x, _)| x == b0) {
                            Some(&(_, y)) => y == b1,
                            // Another buffer's tensors are in that one.
                            None if buffers.iter().any(|&(_, y)| y == b1) => false,
                            None => {
                                buffers.push((b0, b1));
                                true
                            }
                        }
                }
                _ => was == now,
            }
        })
    }

    /// Where the tensors were in one buffer (of type `buft`): the bytes they took from its
    /// start; `None` where they were in more than one.
    ///
    /// # Safety
    /// The tensors are valid.
    unsafe fn one_buffer(&self, buft: ffi::ggml_backend_buffer_type_t) -> Option<usize> {
        let mut one = None;
        let mut end = 0usize;
        for &(t, was) in &self.at {
            if let Placed::At(b, o) = was {
                if one.is_some_and(|x| x != b) {
                    return None;
                }
                one = Some(b);
                // SAFETY: the caller's; the buffer type tells a tensor's size without the
                // buffer (which a failed plan may have freed).
                end = end.max(o + unsafe { ffi::ggml_backend_buft_get_alloc_size(buft, t) });
            }
        }
        Some(end)
    }

    /// The buffer a tensor placed in one ([`Placed::At`]) is in now, if any.
    ///
    /// # Safety
    /// The tensors are valid.
    unsafe fn buffer_now(&self) -> Option<ffi::ggml_backend_buffer_t> {
        self.at.iter().find_map(|&(t, was)| {
            // SAFETY: the caller's.
            let b = unsafe { (*t).buffer };
            (matches!(was, Placed::At(..)) && !b.is_null()).then_some(b)
        })
    }

    /// The bytes the tensors take from the start of `buffer`, placed in it as they were.
    ///
    /// # Safety
    /// The tensors are valid; `buffer` is of their buffer type.
    unsafe fn end(&self, buffer: ffi::ggml_backend_buffer_t) -> usize {
        let mut end = 0usize;
        for &(t, was) in &self.at {
            if let Placed::At(_, o) = was {
                // SAFETY: the caller's.
                end = end.max(o + unsafe { ffi::ggml_backend_buffer_get_alloc_size(buffer, t) });
            }
        }
        end
    }

    /// Gives the tensors (all without memory, all of one buffer before: [`Self::one_buffer`])
    /// their memory again, at their offsets in `buffer`, and their views theirs. Whether all
    /// did.
    ///
    /// # Safety
    /// The tensors are valid and have no memory; `buffer` is of their buffer type and holds
    /// [`Self::end`] bytes.
    unsafe fn place(&self, buffer: ffi::ggml_backend_buffer_t) -> bool {
        // SAFETY: the caller's.
        unsafe {
            if ffi::ggml_backend_buffer_get_size(buffer) < self.end(buffer) {
                return false;
            }
            let base = ffi::ggml_backend_buffer_get_base(buffer) as *mut u8;
            for &(t, was) in &self.at {
                if let Placed::At(_, o) = was
                    && (*t).buffer.is_null()
                    && ffi::ggml_backend_tensor_alloc(buffer, t, base.add(o).cast())
                        != ffi::ggml_status_GGML_STATUS_SUCCESS
                {
                    return false;
                }
            }
            // Views once their sources have memory (a view's source may be a view).
            let mut left: Vec<_> = self
                .at
                .iter()
                .filter(|&&(_, was)| was == Placed::View)
                .map(|&(t, _)| t)
                .collect();
            while !left.is_empty() {
                let before = left.len();
                // A view whose initialization failed has its buffer set all the same: failed
                // here, not taken for placed in the next pass.
                let mut failed = false;
                left.retain(|&t| {
                    if !(*t).buffer.is_null() {
                        return false;
                    }
                    let src = (*t).view_src;
                    if src.is_null() || (*src).buffer.is_null() {
                        return true;
                    }
                    failed |=
                        ffi::ggml_backend_view_init(t) != ffi::ggml_status_GGML_STATUS_SUCCESS;
                    false
                });
                if failed || left.len() == before {
                    return false;
                }
            }
            true
        }
    }
}

/// Takes the memory an allocation gave `tensors` ([`unplanned`]) back off them, so the next
/// allocation plans them again.
///
/// # Safety
/// Valid tensors no node computed into yet.
unsafe fn forget_plan(tensors: &[*mut ffi::ggml_tensor]) {
    for &t in tensors {
        // SAFETY: the caller's.
        unsafe {
            (*t).data = std::ptr::null_mut();
            (*t).buffer = std::ptr::null_mut();
        }
    }
}

/// Whether compute allocators made from now on plan every graph afresh ([`set_fresh_plans`]).
static FRESH_PLANS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes the compute allocators created from now on plan each graph they allocate afresh.
///
/// ggml's graph allocator keeps the plan (every intermediate's offset in its buffer) it made for
/// its previous graph and reuses it for the next one whenever that has as many nodes and leaves
/// and each fits its predecessor's slot: a smaller step of the same shape gets the larger one's
/// offsets. Which tensors overlap then follows the graphs the allocator served before, and
/// ggml-cuda fuses some ops (the MoE weighted sum, #410) only when their memory does not
/// overlap, rounding differently when it does. A planned-afresh graph's layout depends on the
/// graph alone, so a step's sums do not depend on what the server ran before (#459). Costs one
/// planning pass per graph build; kept graphs are built once per shape. `--deterministic`
/// turns it on; off by default, where the plans (and so the bits) stay as they were.
pub fn set_fresh_plans(on: bool) {
    FRESH_PLANS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether compute allocators made now plan every graph afresh ([`set_fresh_plans`]).
pub fn fresh_plans() -> bool {
    FRESH_PLANS.load(std::sync::atomic::Ordering::Relaxed)
}

// SAFETY: owned exclusively; moved between contexts, never shared.
unsafe impl Send for ComputeAllocator {}

impl Drop for ComputeAllocator {
    fn drop(&mut self) {
        unsafe { ffi::ggml_gallocr_free(self.raw.as_ptr()) }
    }
}

impl ComputeAllocator {
    pub fn new(buft: BufferType) -> Self {
        let raw = unsafe { ffi::ggml_gallocr_new(buft.raw()) };
        Self {
            raw: NonNull::new(raw).expect("ggml_gallocr_new failed"),
            buft,
            fresh: FRESH_PLANS.load(std::sync::atomic::Ordering::Relaxed),
            relayout: None,
            moved: std::cell::Cell::new(false),
            failed: std::cell::Cell::new(false),
            shadow: None,
            base: buft,
        }
    }

    /// The buffer type it was made for (before the padding of [`Self::padded`] and the like).
    pub fn base_type(&self) -> BufferType {
        self.base
    }

    /// This allocator with fresh plans on or off ([`set_fresh_plans`] sets the default).
    pub fn with_fresh_plans(mut self, on: bool) -> Self {
        self.fresh = on;
        self
    }

    /// Allocates `graph`'s intermediates: from the previous graph's plan when it fits (ggml's
    /// rule), or, with fresh plans, from a plan of `graph` alone (the buffer is kept unless it
    /// must grow).
    fn alloc(&self, graph: &Graph<'_>) -> bool {
        let raw = graph.raw();
        // A rewrite needing a plan of its own (`post_alloc::set_relayout`): planned as built
        // first, rewritten from that layout, then planned again.
        // SAFETY: a live graph, not allocated yet.
        let relayout = match self.relayout {
            Some(r) if unsafe { (r.wants)(raw, false) } => Some((r, false)),
            Some(_) => None,
            None => unsafe { super::post_alloc::relayout(raw, self.buft) }.map(|r| (r, true)),
        };
        // SAFETY: as above.
        let unplanned = relayout.map(|_| unsafe { unplanned(raw) });
        // Where each plan peaks, while a load measures its prompt step (`plan_peak`).
        // SAFETY: as above.
        let report = super::plan_peak::reporting().then(|| unsafe { self::unplanned(raw) });
        // The plan as built in the shadow, where it is in step (#1183): out of this buffer.
        // A graph no relayout takes is planned here only, and the shadow falls out of step.
        if relayout.is_none() {
            self.out_of_step();
        }
        let shadow = self.shadow.as_ref().filter(|s| s.synced.get());
        let mut unbacked = false;
        let mut ok = match shadow {
            // SAFETY: as above; the shadow's addresses are taken back off the tensors below
            // before anything else plans them.
            Some(s) => unsafe {
                unbacked = s.plan(raw, self.fresh || self.failed.get());
                if !unbacked {
                    forget_plan(unplanned.as_deref().unwrap_or_default());
                }
                unbacked || self.plan(raw, self.fresh)
            },
            None => self.plan(raw, self.fresh),
        };
        if ok && let Some(placed) = &report {
            // The bytes of the allocator that planned it: the shadow's, for a plan out of it.
            let (plan, buffer) = match shadow.filter(|_| unbacked) {
                Some(s) => ("as built, unbacked", s.buffer_size()),
                None => ("as built", self.buffer_size()),
            };
            // SAFETY: allocated just now; `placed` are its tensors.
            unsafe { super::plan_peak::log(raw, placed, plan, buffer) };
        }
        let mut rewritten = false;
        if ok && let Some((r, cuda)) = relayout {
            let unplanned = unplanned.as_deref().unwrap_or_default();
            // SAFETY: allocated just now, nothing computed. Where the plan as built put the
            // tensors, read before the rewrite (whose undo restores the nodes it saved as they
            // were, memory and all, but not the others').
            let built = unsafe { Placement::of(unplanned) };
            // SAFETY: as above; the tensors the plan gave memory are planned afresh, as
            // rewritten. One that must run as built (`Relaid::as_built`) is undone where that
            // plan fails or the rewrite no longer holds then, and the tensors go back to the
            // memory the plan as built gave them; any other is undone where it no longer
            // holds, and the graph is planned afresh. Either undo puts the shadow out of step.
            if let Some(relaid) = unsafe { (r.rewrite)(raw, cuda) } {
                rewritten = true;
                unsafe {
                    forget_plan(unplanned);
                    // The shadow plans it afresh too, as this allocator does now: in step.
                    if let Some(s) = &self.shadow {
                        s.plan_afresh(raw);
                    }
                    ok = self.plan(raw, true);
                    // Undone, it runs as built: no plan as rewritten to log.
                    if relaid.as_built() {
                        if !(ok && relaid.holds(raw)) {
                            relaid.undo(raw);
                            rewritten = false;
                            forget_plan(unplanned);
                            self.out_of_step();
                            ok = self.as_built(raw, unplanned, &built);
                        }
                    } else if ok && !relaid.holds(raw) {
                        relaid.undo(raw);
                        rewritten = false;
                        forget_plan(unplanned);
                        self.out_of_step();
                        ok = self.plan(raw, true);
                    }
                }
            } else if unbacked {
                // Not rewritten: it runs as built, planned here as the shadow planned it (from
                // the same last plan, so at the same offsets). Were they not, the tensors go to
                // the shadow's offsets ([`Self::as_built`]), and the shadow out of step.
                // SAFETY: as above.
                unsafe {
                    forget_plan(unplanned);
                    ok = self.plan(raw, self.fresh);
                    if !(ok && built.is_current()) {
                        tracing::warn!(
                            planned = ok,
                            "a graph planned as built out of its buffer was laid out otherwise \
                             in it: given the offsets planned"
                        );
                        forget_plan(unplanned);
                        self.out_of_step();
                        ok = self.as_built(raw, unplanned, &built);
                    }
                }
            }
        }
        if ok
            && rewritten
            && let Some(placed) = &report
        {
            // SAFETY: as above; a tensor the rewrite added is a node or source of the graph.
            unsafe { super::plan_peak::log(raw, placed, "rewritten", self.buffer_size()) };
        }
        if ok {
            // SAFETY: allocated just now, nothing computed yet; a graph is allocated once
            // (`Context::alloc_graph`), so the rewritten nodes are never planned again.
            unsafe { super::post_alloc::run(graph.raw(), self.buft) };
        }
        ok
    }

    /// Gives `graph`'s tensors (`unplanned`, without memory now) the memory the plan as built
    /// gave them (`built`), after a rewrite planned again was undone: what the rewrite read off
    /// that layout (which sums ggml-cuda fuses) is then what runs. A plan of the graph alone
    /// lays it out the same unless the plan as built was the previous graph's (ggml reuses a
    /// plan a graph fits), so the graph is planned afresh first, and where that puts any tensor
    /// elsewhere, each goes back to its offset in the allocator's buffer, grown to hold them if
    /// it must. False, logged, where that fails: the graph does not run in another layout.
    ///
    /// # Safety
    /// As [`Self::plan`]; `unplanned` and `built` are `graph`'s ([`unplanned`],
    /// [`Placement::of`]).
    unsafe fn as_built(
        &self,
        raw: *mut ffi::ggml_cgraph,
        unplanned: &[*mut ffi::ggml_tensor],
        built: &Placement,
    ) -> bool {
        // SAFETY: the caller's.
        unsafe {
            let planned = self.plan(raw, true);
            if planned && built.is_current() {
                return true;
            }
            let Some(need) = built.one_buffer(self.buft.raw()) else {
                tracing::error!(
                    "a rewrite planned again was undone, and the graph's plan as built spans \
                     buffers a plan of its own lays out otherwise: not run"
                );
                return false;
            };
            // ggml's buffers only grow: after a plan, the allocator's holds what an earlier
            // one gave this graph unless a failed plan freed it, or the plan as built was the
            // shadow's (then it may be smaller, and grows).
            let buffer = if planned { built.buffer_now() } else { None };
            forget_plan(unplanned);
            let buffer = match buffer {
                Some(b) if ffi::ggml_backend_buffer_get_size(b) >= built.end(b) => Some(b),
                _ => self.grown(need),
            };
            let placed = buffer.is_some_and(|b| built.place(b));
            if !placed {
                forget_plan(unplanned);
                tracing::error!(
                    bytes = need,
                    "a rewrite planned again was undone, and the graph's memory as built could \
                     not be given back: not run"
                );
            }
            placed
        }
    }

    /// Puts the shadow, if any, out of step: this allocator planned a graph it did not.
    fn out_of_step(&self) {
        if let Some(s) = &self.shadow {
            s.synced.set(false);
        }
    }

    /// The allocator's buffer, grown to at least `bytes` (as [`Self::reserved`] grows it).
    /// None if that allocation fails.
    fn grown(&self, bytes: usize) -> Option<ffi::ggml_backend_buffer_t> {
        // A graph of one leaf of `bytes` bytes: allocated from the allocator's buffer, at its
        // start, the buffer grown first if it must.
        let ctx = Context::new(1, 1);
        let t = ctx.new_tensor(super::types::I8, &[bytes.max(1) as i64]);
        let mut graph = ctx.new_graph(1);
        graph.expand(t);
        self.out_of_step();
        let ok = self.plan(graph.raw(), true);
        // SAFETY: `t` is a valid tensor; its buffer is the allocator's, which outlives `ctx`.
        let b = unsafe { (*t.raw()).buffer };
        (ok && !b.is_null()).then_some(b)
    }

    /// Plans `graph` (`fresh`: from a plan of its own, else from the previous one when it
    /// fits) and gives its intermediates memory. After a plan that failed, afresh: ggml keeps
    /// the failed plan and frees the buffer it could not grow, and a graph fitting that plan
    /// would get memory in no buffer.
    fn plan(&self, raw: *mut ffi::ggml_cgraph, fresh: bool) -> bool {
        // SAFETY: a live allocator and graph. A plan whose leaf slots do not fit the graph's
        // leaves (ggml would give them none, or too little: #1375) is made afresh.
        let fresh = fresh || self.failed.get() || unsafe { stale_leafs(self.raw, raw) };
        // SAFETY: a live allocator and graph; reserving plans the graph and grows the buffer
        // if needed, and the allocation then finds the plan valid for this graph.
        let ok = unsafe {
            (!fresh || ffi::ggml_gallocr_reserve(self.raw.as_ptr(), raw))
                && ffi::ggml_gallocr_alloc_graph(self.raw.as_ptr(), raw)
        };
        self.failed.set(!ok);
        if !ok {
            self.moved.set(true);
            // The OOM this plan hit was reported by printing and returning null: it stays in
            // this thread's CUDA last-error slot, and the next op that checks it - a kernel
            // launch of ggml's, an external op's launcher - would be blamed for it. The
            // failure is handled here, so take it off the slot (see `clear_cuda_last_error`).
            clear_cuda_last_error();
        }
        ok
    }

    /// Whether a plan has failed since the last one succeeded: the failed plan freed the
    /// buffer it could not grow (and a later plan may have given it another, elsewhere), so
    /// the kept graphs allocated from here point into memory that is gone. They must not run
    /// before the next successful [`Context::alloc_graph_shared`] tells its caller, as it
    /// does, that the buffer moved and they may be dropped. Reads without clearing.
    pub fn poisoned(&self) -> bool {
        self.failed.get() || self.moved.get()
    }

    /// ggml's allocator, for tests that read its plan ([`super::leaf_plan`]).
    #[cfg(test)]
    pub(crate) fn raw_for_tests(&self) -> *const ffi::ggml_gallocr {
        self.raw.as_ptr()
    }

    /// This allocator taking `r` on every graph it allocates (whatever its buffer type), as
    /// `cuda: false`: for tests of a [`super::post_alloc::Relayout`] on the CPU.
    #[cfg(test)]
    pub(crate) fn with_relayout(mut self, r: super::post_alloc::Relayout) -> Self {
        self.relayout = Some(r);
        self
    }

    /// [`Self::new`] over a buffer type that allocates more than the graph needs (a quarter
    /// and 64 MiB more), so graphs that each need a little more than the one before fit the
    /// buffer for a while instead of reallocating it every time (see `padded`). Costs that
    /// memory per allocator.
    pub fn padded(buft: BufferType) -> Self {
        Self::over(buft, super::padded::Pad::Quarter)
    }

    /// [`Self::padded`] for the bounded host tier's staged passes (#37): where the quarter
    /// does not pad, [`super::PASS_PAD`] as far as 512 MiB stays free, room for the next
    /// pass's slightly bigger graph.
    pub fn pass(buft: BufferType) -> Self {
        Self::over(buft, super::padded::Pad::Pass)
    }

    /// [`Self::padded`] with a little headroom only (a sixty-fourth and 16 MiB): for graphs that
    /// each need a few KiB more than the one before (#363: an integrated GPU's prompt chunks,
    /// whose 1.5 GiB buffer was freed and allocated again for every second chunk). Graphs a
    /// relayout rewrites are planned as built out of the buffer ([`Self::with_unbacked_plans`]),
    /// which then holds the plans they run in (#1183).
    pub fn headroom(buft: BufferType) -> Self {
        Self::over(buft, super::padded::Pad::Light).with_unbacked_plans()
    }

    /// This allocator planning the graphs a relayout rewrites as built in a [`Shadow`] (address
    /// space only), so its buffer is sized by the plans its graphs run in: as rewritten, or as
    /// built where the rewrite is not taken or undone. The layouts are the same as without it.
    pub(crate) fn with_unbacked_plans(mut self) -> Self {
        self.shadow = Shadow::new(self.buft);
        self
    }

    fn over(buft: BufferType, pad: super::padded::Pad) -> Self {
        let over = super::padded::over(buft.raw(), pad);
        let raw = unsafe { ffi::ggml_gallocr_new(over) };
        Self {
            raw: NonNull::new(raw).expect("ggml_gallocr_new failed"),
            buft: BufferType(NonNull::new(over).expect("a padded buffer type")),
            fresh: FRESH_PLANS.load(std::sync::atomic::Ordering::Relaxed),
            relayout: None,
            moved: std::cell::Cell::new(false),
            failed: std::cell::Cell::new(false),
            shadow: None,
            base: buft,
        }
    }

    /// Bytes currently reserved for intermediates.
    pub fn buffer_size(&self) -> usize {
        unsafe { ffi::ggml_gallocr_get_buffer_size(self.raw.as_ptr(), 0) }
    }

    /// [`Self::new`] with its buffer allocated now, `bytes` big: a graph that needs no more
    /// later allocates from it without a device allocation of its own. One that needs more
    /// grows it as usual.
    pub fn reserved(buft: BufferType, bytes: usize) -> Result<Self, GgmlError> {
        let a = Self::new(buft);
        // A graph of one leaf of `bytes` bytes: the allocator plans it and allocates its buffer.
        let ctx = Context::new(1, 1);
        let t = ctx.new_tensor(super::types::I8, &[bytes.max(1) as i64]);
        let mut graph = ctx.new_graph(1);
        graph.expand(t);
        // SAFETY: a live allocator and graph; reserving plans the graph and allocates the
        // allocator's buffer without touching the graph's tensors (it remembers no pointer to
        // them past the next plan).
        let ok = unsafe { ffi::ggml_gallocr_reserve(a.raw.as_ptr(), graph.raw()) };
        if ok {
            Ok(a)
        } else {
            // The failed allocation was reported by printing and returning null: see
            // [`ComputeAllocator::plan`] on the last-error slot it leaves behind.
            clear_cuda_last_error();
            Err(GgmlError::Alloc {
                bytes,
                buffer: buft.name(),
            })
        }
    }

    /// This allocator (new: it has allocated nothing yet) with its buffer allocated now, at
    /// least `bytes` big, and written once (zeros), so the buffer's memory is in place before a
    /// graph runs in it. Its plan is then one of a single leaf, as [`Self::reserved`] leaves
    /// it: the next graph is planned afresh, as in a new allocator, and only the buffer's size
    /// differs.
    pub fn touched(self, bytes: usize) -> Result<Self, GgmlError> {
        let ctx = Context::new(1, 1);
        let t = ctx.new_tensor(super::types::I8, &[bytes.max(1) as i64]);
        let mut graph = ctx.new_graph(1);
        graph.expand(t);
        // The shadow plans the leaf too (afresh, as this new allocator does): in step.
        if let Some(s) = &self.shadow {
            // SAFETY: a live graph whose leaf has no memory.
            unsafe { s.plan_afresh(graph.raw()) };
        }
        // SAFETY: a live allocator and graph; allocating plans the graph's one leaf, allocates
        // the buffer and points the leaf into it (the leaf is dropped with `ctx`, and the
        // allocator keeps no pointer to it past its next plan).
        let ok = unsafe { ffi::ggml_gallocr_alloc_graph(self.raw.as_ptr(), graph.raw()) };
        if !ok {
            return Err(GgmlError::Alloc {
                bytes,
                buffer: self.buft.name(),
            });
        }
        t.memset(0, t.nbytes(), 0);
        Ok(self)
    }
}

/// Takes whatever this thread's CUDA last-error slot holds off it: a plan's failure was
/// reported to us (printed and returned as null by ggml's allocation), and a left-over code
/// waits in the slot to be blamed on the next op that checks. See
/// [`crate::residency::cuda::clear_thread_last_error`]; without CUDA there is no slot.
#[cfg(feature = "cuda")]
fn clear_cuda_last_error() {
    crate::residency::cuda::clear_thread_last_error();
}

/// [`clear_cuda_last_error`] without a CUDA runtime.
#[cfg(not(feature = "cuda"))]
fn clear_cuda_last_error() {}

/// The compute buffer `graph`'s intermediates need in `buft`, planned by a fresh allocator
/// without allocating (what an allocation that failed asked for).
fn graph_buffer_size(buft: BufferType, graph: &Graph<'_>) -> usize {
    let a = ComputeAllocator::new(buft);
    let mut size = 0usize;
    // SAFETY: a fresh allocator of one buffer (null buffer ids: all in buffer 0) plans the
    // live graph without allocating or touching its tensors; `size` has room for one buffer.
    unsafe {
        ffi::ggml_gallocr_reserve_n_size(
            a.raw.as_ptr(),
            graph.raw(),
            std::ptr::null(),
            std::ptr::null(),
            &mut size,
        )
    };
    size
}

#[cfg(test)]
mod tests;
