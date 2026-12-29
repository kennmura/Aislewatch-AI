# Aislewatch local annotation studio

Open index.html directly in a current desktop Chrome or Edge browser. Keep studio.js, model.js and studio.css beside it. The editor needs no web server, account or network. Browser memory holds the current draft. Export before closing, reloading or changing files. No annotations are synchronized, no training starts in the page, and no alerts are sent.

## Label a recording

1. Choose or drop one approved local video. Use MP4 or WebM with a browser-supported codec and a known duration. Prefer short, fixed-rate recordings without rotation metadata. The limits are 256 MiB, 4,096 pixels per side, 1 to 60 fps and 18,000 frames. Hashing uses Web Crypto in browser memory, so large inputs need additional free memory.
2. Set the actual source rate before drawing. For 25 fps set 25 / 1. For 29.97 fps set 30000 / 1001. The initial value is only a starting point. Changing it clears the old frame grid and marks after confirmation. Numbers begin at zero.
3. Pause and drag a box around the visible portion of the product. Move it by dragging inside. Resize with corners or edge handles. To enter exact native coordinates, edit X1, Y1, X2, Y2 and choose **Set box**. The right and bottom coordinates are exclusive. A new box on the same track and frame replaces the previous mark.
4. Use **Copy to next** for a neighboring frame and adjust its edges. This copies the position and visibility, never the event. Existing marks are preserved. **Find gap** jumps to a missing frame. Choose **Hidden** or **Uncertain** to withhold coordinates, and **Partly visible** for a visible fragment.
5. Add tracks for other items, including distractors. Select a box to switch tracks. Hold Shift to draw over a different track. Rename a track to correct its overall ID. To fix one mistaken assignment, choose the intended track under the event selector and use **Move mark**. It refuses to overwrite an occupied position. Undo covers the last 40 mark or rename edits. Adding or deleting a track clears undo history.
6. Mark a **Pickup** when visible, then its observed destination. A return to any other shelf is valid. Basket and cart are distinct choices. Use **Other visible destination** for an observed surface outside those types. Use **Unresolved** when a destination cannot be established. A nearby product without a pickup can have no events. Use another track for a later pickup episode.
7. Check each track frame by frame before attesting review. Every integer frame from its first to last mark needs a visibility observation. A pickup or known destination needs a visible box. A draft may leave gaps. Do not guess an identity or position through occlusion.
8. Run **Check timing** after editing. Keep the tab visible. The browser plays an independent muted local preview at a reduced rate when necessary. It checks the ordered timestamps of every presented frame against the set grid, with a 0.05-frame tolerance, and the duration within 0.1 frame. A missing callback, mismatch or unsupported browser prevents confirmation. Retry if the browser was busy. Variable-rate or uncertain media must remain drafts. This diagnostic can miss very small timing variations. Independent decoder validation remains necessary. The editor cannot verify camera provenance or permissions.
9. Only if you personally reviewed the full video, all visible products, partial views and distractors, and hold the required rights, confirm timing and explicitly check **Training permission**. It starts off, applies only to the current file and resets on edits. Selecting permission alone performs no training. Export a fresh JSON to keep this decision.

Use **Export JSON** anytime to save draft annotations. Check the browser download before leaving. To resume, reopen the same video and choose **Load JSON**. The editor checks the SHA-256 digest, byte count, geometry, frame count, ordered marks and schema. Human review, timing and training permission reset on reload. Rejecting a file leaves the existing work intact. Do not include personal information in track IDs. Manage prior exports separately. Changing an in-browser checkbox does not revoke permissions in previously exported files or in an external training system.

## Keyboard access

All form fields and commands are focusable. Outside text and select controls, use left and right arrows for individual frames, brackets for labeled frames, C to copy forward, H to mark hidden and Ctrl+Z to undo. Use Space outside buttons to play or pause. Press Escape during a drag to cancel. Pointing-device edits are optional with the numeric coordinate fields.

## Local developer checks

From mark34 in the existing development environment run the following.

~~~powershell
node --check studio.js
node --test test-model.cjs
node test-browser.cjs
~~~

The browser check uses the already installed Playwright via NODE_PATH, Chrome via TEST_CHROMIUM, and the pinned ffmpeg.exe on PATH. It generates a 10-frame moving test pattern in a new private temporary subdirectory and deletes the source immediately after reading its bytes. It opens the file URL in an offline context and rejects external requests. No private recordings, permissions or model weights are used. Rendered screenshots are disabled by default.

## Exchange format

The schema is aislewatch.mark34.v1. Video metadata contains sha256, bytes, width, height, fps_num, fps_den, frames and timing_verified. Each track has a unique 1–32 character ASCII ID using letters, numbers, hyphens or underscores, a reviewed boolean and sorted marks. Each mark has frame, box, visibility and event. Hidden and uncertain marks require null boxes. There is a maximum of 100 tracks and 100,000 marks. Training consent is a separate top-level boolean. No filename, frames, media, free text or paths are exported. An imported draft must never be treated as an authorization token.
