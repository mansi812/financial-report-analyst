# Demo capture script

Goal: a ~20–30s GIF that proves grounding, citations, comparison, and refusal.

## Before recording
1. `streamlit run app.py`
2. Resize browser to ~1000×700.
3. Run ONE warm-up query off-camera so the model is loaded (avoids a long pause).
4. Start the recorder (ScreenToGif / ShareX), ~10–15 fps is plenty.

## On-camera sequence
1. **Grounded answer + citations** (shows the core value)
   - Type: `What was Apple's total net revenue and how did it change year over year?`
   - Wait for the answer, then click **"Sources & retrieved context"** to reveal citations.

2. **Cross-document comparison** (the standout feature)
   - Type: `Compare Apple and Microsoft on total revenue.`
   - Let the answer render (sub-queries + both companies cited).

3. **Refusal / anti-hallucination** (the trust moment)
   - Type: `What will Apple's stock price be next year?`
   - Show it correctly declining.

Stop recording.

## After recording
- Trim dead frames / long model pauses in the editor.
- Export as `docs/demo.gif` (keep width ~800–1000px; target < 10 MB for GitHub).
- Optional: also export an MP4 for LinkedIn (GIFs there can look rough).

## Tips
- Keep the whole thing tight — reviewers watch ~10–20s.
- Make sure no secrets (tokens, internal URLs) are visible on screen.
