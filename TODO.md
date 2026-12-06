# TODO.md - Sunny & Nui Distinguisher

## e01 - first experiment labeling my cats with Label Studio
- [x] labeling my cats: create a simple html UI that shows sequentially every picture on the folder my_pets on label studio, this lets me then toggle with s for sunny and n for nui. This should then save the cats picture into the correct folder (cat_nui and cat_sunny).

## e02 - experiment infrastructure
- [x] documentation scaffold: German report + slides (HSLU look), experiment notes
- [x] manifest + leak-free frozen splits (near-duplicate groups)
- [x] W&B tracking, shared metrics, runner with 5-fold CV; majority baseline
- [x] GPUhub runner ported from SAC0
- [x] fix `WANDB_TEAM` in `.env` to the team entity `janick-steffen-hslu` (not `-org`)
- [x] add `gpuhub_token` to `.env` (token verified)
- [x] GPUhub verified: setup, push, first A16 job (e03)
- [x] same-session leak found and fixed -> splits personal_v2 (e03)

## Next experiments (see docs/experiments/README.md)
- [x] a01 colour histogram
- [x] b01 frozen embeddings: DINOv2 0.953 bal. acc on v2
- [x] b03 cat crop: DINOv2 does not rely on background (0.971 with mask); a01 colour histogram did (falls to chance)
- [x] a02 SIFT + BoVW sweep (best: dense k=1024, 0.642 on masked cats)
- [ ] b04 Grad-CAM / attention maps: which fur patches does DINOv2 use?
- [ ] b02 fine-tuning on GPUhub
- [ ] c01 body scan: export the iPhone LiDAR scan (.obj/.ply with texture) into data/raw/3d/

## Later
- [ ] Docker image for the correction service (after phase 0 / poller)

# CLAUDE.md todos here