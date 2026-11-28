# Project Guidelines: BENIN Fongbe Tonal ASR Challenge

- Read `HANDOFF.md` first (current status, running Kaggle jobs, next steps).
- Check `git status` before editing.
- Log experimental runs with validation WER and RTF metrics.
- All models must adhere to frugality bounds: <= 1000 MB disk, <= 2 GB peak RAM, RTF <= 1.0 on a single CPU thread.
- Always apply `syllabify()` to transcriptions before computing WER and submitting.
- Ask user before pushing submissions to Zindi.
