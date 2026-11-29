//! Counts requests that are still being served, so a shutdown can log how many it is
//! waiting for. A request counts from the moment it enters until its response body has been
//! fully sent or dropped, so a streaming response stays counted for the whole stream.
//!
//! When a shutdown stops waiting ([`InFlight::close`]), every body still streaming ends where it
//! is, so the response finishes properly (the chunked terminator is sent) instead of the
//! connection dropping mid-body, which browsers report as `net::ERR_INCOMPLETE_CHUNKED_ENCODING`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::middleware::Next;
use axum::response::Response;
use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use super::AppState;

/// Shared counter of requests in flight, and the switch that ends their bodies at shutdown.
#[derive(Clone, Default)]
pub struct InFlight {
    count: Arc<AtomicUsize>,
    closed: CancellationToken,
}

impl InFlight {
    pub fn count(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }

    /// Ends every response body still being sent (and every later one) after the bytes already
    /// produced. Called when a shutdown stops waiting for the requests in flight.
    pub fn close(&self) {
        self.closed.cancel();
    }

    fn enter(&self) -> Guard {
        self.count.fetch_add(1, Ordering::SeqCst);
        Guard(self.count.clone())
    }

    /// `body` holding `guard` (from [`InFlight::enter`]) until it ends or is dropped, and cut
    /// short by [`InFlight::close`].
    fn body_with(&self, body: Body, guard: Guard) -> Body {
        let stream = body
            .into_data_stream()
            .take_until(self.closed.clone().cancelled_owned())
            .inspect(move |_| {
                let _ = &guard;
            });
        Body::from_stream(stream)
    }
}

struct Guard(Arc<AtomicUsize>);

impl Drop for Guard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub async fn track(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let guard = state.in_flight.enter();
    let response = next.run(req).await;
    // The guard rides inside the body stream, so it is released when the body ends or the
    // client goes away, not when the response head is returned.
    let (parts, body) = response.into_parts();
    Response::from_parts(parts, state.in_flight.body_with(body, guard))
}

#[cfg(test)]
mod tests;
