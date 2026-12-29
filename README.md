# Aislewatch AI

Aislewatch is a local video review prototype for retail teams. It detects changes near shelves, follows merchandise across frames and lets a reviewer record where an item went. A camera losing sight of a product leaves an open question. Staff review the evidence and can mark the outcome unresolved.

**Development source only.** Commercial performance, hardware capacity and real-store reliability remain unverified. This repository contains no store footage, trained weights, customer records, production credentials or private evaluation data.

## Try the annotation editor

Clone the repository, then open [mark34/index.html](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/mark34/index.html) from disk in Chrome or Edge. No server or account is needed. Choose a short local clip you have permission to use. You can also use the generated clip below.

Draw a box around one visible item, copy it to the next frame and adjust its edges. Use **Hidden** when the item disappears. Add separate tracks for nearby products, label pickup and destination events, then export a JSON draft before closing the tab. Training permission starts off. The [editor guide](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/mark34/README.md) covers timing, corrections and permissions.

## Run the local dashboard

Use Python 3.11–3.13 and an FFmpeg executable on your PATH with libx264, lavfi, drawbox, RTSP and concat support. Start with a clean checkout and a short path on Windows. The commands below run from the repository root in PowerShell.

~~~powershell
cd developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:AISLEWATCH_HOME = Join-Path $env:LOCALAPPDATA "Aislewatch-Local-Demo"
& $py tools/make_fixture.py
ffmpeg -y -loglevel error -i samples/shelf-test.mp4 -frames:v 1 samples/shelf-test.jpg
& $py run.py --check
& $py run.py --no-browser
~~~

Open [127.0.0.1:8765](http://127.0.0.1:8765/) and create a local owner account. Select the sample events option during setup to inspect the review workflow. Keep the data directory private and outside the checkout. Use a fresh directory and leave camera, managed service and notification settings unconfigured for this demo. Press Ctrl+C in the terminal to stop.

On macOS or Linux, use the same application directory, create a virtual environment with `python3 -m venv .venv`, set `export AISLEWATCH_HOME="$HOME/.aislewatch-local-demo"` and replace `& $py` with `.venv/bin/python` in the commands above.

The fixture generator draws an eight-second shelf scene locally. The self-test expects one persistent shelf change and decodes the saved clip. It checks video processing and playback. It cannot establish merchandise tracking accuracy.

## Run the public smoke tests

After generating both sample files, stop the dashboard and run these commands from the same application directory. The JavaScript checks use Node.js 22.

~~~powershell
& $py -m unittest discover -s tests -p test_item_fusion.py
& $py -m unittest discover -s tests -p test_journey.py
& $py -m unittest discover -s tests -p test_api.py
node tests/ui.mjs
node --test mark34/test-model.cjs
~~~

## Source map

The [application directory](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow) retains the original layout so modules can resolve their relative imports and research paths.

| Area | What to inspect |
| --- | --- |
| [edge](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/edge) and [web](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/web) | Local API, SQLite storage, video processing, reviewer permissions and dashboard |
| [arms34](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/arms34) | Compares automatic tracking with pickup-only hints and visible-frame boxes. Assisted results stay separate. |
| [mark34](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/mark34) and [review34](release/review34) | In-browser annotation, validation, independent permission checks and experimental incremental fitting |
| [winbench34](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/winbench34) | Windows benchmark for timing, frame loss and system utilization on a pinned workload |
| [tests](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/tests) and [tools](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/tools) | Regression tests, synthetic fixtures, research utilities and offline analysis |

Numbered modules are experiments and may require additional packages or private inputs. The full research suite, benchmark, model-specific detectors, packaging and authorized training workflows depend on materials deliberately omitted from this checkout. Keep their integrity checks intact. The separate seller service is outside this snapshot.

## Attribution

The web interface uses Lucide and Feather icon paths. See the [included icon licenses](developer/workspace/Aislewatch-Tracking-014/Aislewatch-Flow/web/LUCIDE-LICENSE.txt). The public copy uses system fonts. The research code references external datasets and models. Obtain permission for any inputs separately. No third-party recordings, fitted models or annotation exports are bundled.
