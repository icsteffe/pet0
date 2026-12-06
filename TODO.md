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

## Phase 0 - Petlibro API (see docs/api_findings.md)
- [x] login (main account, EU via US host), Luma PLLB001 listed
- [x] visits endpoint `/device/workRecord/list`: Luma label + 1920x1080 thumbnail per visit
- [x] `sunnynui.data.sync`: backfill visits + thumbnails to data/raw/luma/ (read-only); 393 visits, 174 pictures
- [x] sync command documented in README (run at least every ~4 weeks: pictures vanish after ~30 days)
- [x] label the Luma visits: 174 (Luma itself 62 % correct, e04)
- [x] Luma frozen splits (e05) + DINOv2 + mask on Luma frames (b06): 0.956 vs. Luma 0.648 on the same dev visits
- [ ] `--final` once on the Luma test set (34 visits): DINOv2 (Luma) and a02, Luma on the same visits
- [ ] day vs. night check (context confound: 27/33 night visits are Sunny)
- [ ] video per visit (`videoId`): find the endpoint (more frames per visit)
- [ ] capture the reassign request with mitmproxy (iPhone first), replay once on a verified visit
- [ ] token lifetime, rate limits, subscription dependence

## Next experiments (see docs/experiments/README.md)
- [x] a01 colour histogram
- [x] b01 frozen embeddings: DINOv2 0.953 bal. acc on v2
- [x] b03 cat crop: DINOv2 does not rely on background (0.971 with mask); a01 colour histogram did (falls to chance)
- [x] a02 SIFT + BoVW sweep (best: dense k=1024, 0.642 on masked cats)
- [ ] b04 Grad-CAM / attention maps: which fur patches does DINOv2 use?
- [ ] b02 fine-tuning on GPUhub
- [x] c01 body scan: both cats in data/raw/3d/ (OBJ + texture)
- [x] c02 fur patches in 3D (dark/orange/white maps for both cats)
- [ ] c03 render top-down patch templates in Luma-like poses
- [ ] quick test: orange/white share on masked photos with the c02 class centres (explains a01 at chance?)

## Later
- [ ] Docker image for the correction service (after phase 0 / poller)

# CLAUDE.md todos here