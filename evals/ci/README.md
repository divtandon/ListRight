# CI eval set

20 test photos for the eval regression gate (`scripts/ci_eval.py`, run in GitHub Actions).
Each is a held-out product photo pasted onto another product's room photo, with the item's
true outline in `masks/`. Made by `scripts/make_pasted_photos.py`.

Images: [Amazon Berkeley Objects (ABO)](https://amazon-berkeley-objects.s3.amazonaws.com/index.html),
CC BY 4.0, by Amazon.com. Changed: cut out, resized and pasted onto other ABO images.
