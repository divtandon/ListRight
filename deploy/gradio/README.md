---
title: ListRight
emoji: 🏷️
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Photo to listing details from eBay's standard values
---

# ListRight

Take a photo of something you want to sell and tap it. ListRight cuts the item out, flags photo
problems, and fills in the listing details using only eBay's standard values. When it isn't sure,
it asks you instead of guessing.

**Open the app full-screen:** https://divtandon-listright.hf.space (inside the embedded view on
huggingface.co the browser blocks the stay-logged-in cookie, so a reload logs you out).

Free CPU hardware: a photo takes about 5 to 10 seconds, and the first visit after a quiet spell
waits about a minute while the Space wakes up.

Source code, evaluation numbers and known limitations: https://github.com/divtandon/ListRight

Product catalog: [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html),
CC BY 4.0.
