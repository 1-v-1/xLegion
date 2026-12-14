# Legion website

The project site for GitHub Pages: plain HTML and CSS, no build step, no third-party JS, CSS or fonts. It looks like
the web UI (`web/`): the same palette, mark and type, light and dark from the system setting.

| Page | |
|---|---|
| `index.html` | Home: the README's banner, headline numbers, machines, quick start, latest posts |
| `features.html` | What Legion does |
| `models.html` | Supported models per machine: hand-written intros and run-command links, and a `<!-- readme-tables: <README ### heading> -->` marker where `publish.sh` puts that model's README tables |
| `dashboard.html` | Screenshots of the live dashboard (`legion top`), one section per kind of machine |
| `blog/index.html` | The list of posts; posts are `blog/YYYY-MM-DD-slug.html` |
| `screens/*.html` | Dashboard captures as coloured text, shown in frames on `dashboard.html` |
| `assets/style.css` | The one stylesheet |
| `tools/ansi2html.py` | Turns a terminal capture into a `screens/` page (Python standard library only) |
| `tools/contributors.py` | Fills the home page's contributors strip from the GitHub API at publish time (`gh api`, else the public REST API; bots skipped; on failure only the Contribute link stays) |
| `tools/readme_tables.py` | Fills the Models page's markers from the README's per-machine tables (standard library only) |

The banner (`docs/legion.png`) and the icon (`web/legion.svg`) are not copied here: `publish.sh` adds them to
`assets/` when it publishes.

The benchmark numbers on the Models page are not copied by hand either: `publish.sh` runs `tools/readme_tables.py`,
which reads the README's `## Performance` section (`###` per model, `####` per machine, one row per engine) and puts
each model's tables at its marker. Per machine: Legion's rows, then a `<details>` with the whole table (every
engine, Legion's rows tinted, the best value of each column bold).

"Best" follows the README's bold: like with like. Rows compete only with rows of the same kind of weights: GGUF
(the GGUF rows, llama.cpp, Project Maya, Strata) against GGUF, safetensors (NVFP4, FP8, BF16; vLLM) against
safetensors, and on tables with a RAM column only rows with the same RAM. Within that group the highest value of each
number column is bold, whichever engine has it; a range such as 44-64 counts as its middle; a group with one value
in a column gets no mark. A new README model section needs a marker on the
page; the script names any section no marker uses, and stops on a marker with no section. Opening `site/models.html`
straight from the repo shows the page without its tables: preview through `publish.sh --out`.

## Preview

```sh
site/publish.sh --out /tmp/legion-site
python3 -m http.server -d /tmp/legion-site 8000     # then open http://localhost:8000/
```

The directory must be new, empty or an earlier preview (which is emptied first, so removed pages go too), and outside
`site/`.

## Publish

GitHub Pages serves a branch's root or its `docs/` folder, so the site goes to its own branch, `gh-pages`:

```sh
site/publish.sh
```

It copies the site into one new commit on top of `gh-pages` (the branch's first commit the first time) and pushes it;
`--no-push` only makes the commit. Once, in the repository's settings: **Pages > Build and deployment > Deploy from a
branch > `gh-pages`, `/ (root)`**. The site is then at `https://eelgaev.github.io/Legion/`.

## A new blog post

1. Copy `blog/_template.html` to `blog/YYYY-MM-DD-slug.html` and write it. Charts are before/after bars: each bar's
   `width` is its value over the chart's largest value.
2. Add it at the top of the list in `blog/index.html`, and in "From the blog" on `index.html`.
3. Numbers come from measured runs (the README's tables, the run docs or a pull request), never estimates.

## A new dashboard screenshot

Run `legion top` (or `serve --tui`) in a tmux pane of a fixed size, then capture it with its colours:

```sh
tmux new-session -d -s top -x 160 -y 50 'COLORTERM=truecolor legion top --url http://localhost:8090'
# Wait (up to 30 s) for a full frame with live numbers; a capture taken at once can be empty or partial.
for i in $(seq 30); do tmux capture-pane -p -t top | grep -q 'tok/s' && break; sleep 1; done
sleep 3   # let the rates settle over a few refreshes
tmux capture-pane -e -p -t top > screen.ansi
python3 site/tools/ansi2html.py screen.ansi site/screens/<machine>.html --cols 160 --title "Legion dashboard: <machine>"
```

The tool prints the aspect ratio for the frame (`960 / 600` for 160 x 50). On `dashboard.html`, replace the machine's
"Screenshot coming" block with a `<figure class="screen">` like the others, with that ratio. 160 x 50 shows the full
layout; 100 x 30 the compact one.

Public pages: no host names, IP addresses (other than `localhost` and the RFC 5737 examples), user names or local
paths. Check a capture's header and log lines before adding it.
