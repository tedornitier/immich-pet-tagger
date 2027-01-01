# immich-pet-tagger

Automatic pet tagging for Immich. Identifies your pets in new photos and tags them as people in Immich, the same way Immich tags human faces, but for cats, dogs, or any visually distinct subject.

Uses CLIP embeddings and a few reference photos you provide. No cloud services, no training required, runs entirely on your own hardware as a Docker sidecar alongside Immich.

![Pet Tagger UI showing a pet's possible missed photos and a past scan result](screenshot.png)

## How it works

1. You enroll your pets via a web UI: provide a few reference photos and a short description
2. A logistic regression classifier is trained locally on CLIP embeddings of those references
3. Every hour (by default), new photos are scanned: YOLO detects and crops any animals in the photo, then each crop is embedded with CLIP and classified against your pets
4. Matching pets are tagged in Immich
5. Pets appear in Immich's People section just like humans

## Features

- **Import from Immich**: if Immich already recognizes your pet as a person, import them in one click. The tool picks up to 20 evenly distributed reference photos automatically.
- **Find references**: uses a two-stage search to surface candidates. Your reference photos are used as visual queries against Immich's smart search, and the local classifier re-ranks the results by pet probability. Falls back to text search using your description when no refs exist yet.
- **One button per pet**: every photo list shows an add button for each of your pets, so a photo of another pet found while working on one can go straight to the right one.
- **Not a pet**: mark detections that are none of your pets, like empty rooms, objects or other species, so the classifier learns what not to tag. It works on the crop you pick, so marking a false detection doesn't affect your pet in the same photo. A look-alike animal that isn't yours is better ignored than marked, since it would blur the line between it and your pet.
- **Find candidates for "not a pet"**: samples 50 random photos from your library, scores them with the classifier, and shows the ones it is unsure about for bulk review.
- **Ignored list**: photos you ignore stop showing up in suggestions. You can see and restore them from **Ignored** in the sidebar.
- **Date ranges**: restrict a pet to photos taken within a specific period (useful for pets that have passed away or were adopted later).
- **Scan controls**: set the scan start date and trigger a scan from the sidebar; the last scan stats are shown live.
- **Manage pets**: rename a pet, remove it from Pet Tagger only (keeps it and its tags in Immich untouched, so you can re-import later), delete it entirely (also removes the person and all its tags from Immich), or reset its Immich tags (untags every photo but keeps your curated reference photos so you can start tagging fresh).
- **Tagging accuracy** (📊 icon in the sidebar, or `/accuracy.html`): dry-run classifies a date range and compares it against your existing Immich tags, so you can see recall/false-positive rates and tune thresholds before trusting a full scan.

## Requirements

- Immich running and reachable over HTTP (tested with v3.3.6)
- Docker (on the same host or any machine that can reach Immich on the network)
- An Immich API key with the following permissions:

  | Permission | Reason |
  |---|---|
  | `asset.read` | Search results and asset metadata |
  | `asset.view` | Loading thumbnails |
  | `person.create` | Creating a new pet as a person in Immich |
  | `person.read` | Reading existing persons and thumbnails |
  | `person.update` | Renaming a pet |
  | `person.delete` | Deleting a pet |
  | `person.reassign` | Assigning a face to a person |
  | `face.create` | Writing face entries (the actual tagging) |
  | `face.read` | Checking existing faces on an asset |
  | `face.delete` | Removing face entries on ref removal or pet deletion |
  | `user.read` | Identifying the API key's owner, so photos owned by other users (partner sharing) are skipped |
  | `tag.create` | Only with `TAG_NAME`: creating the review tag on first use |
  | `tag.asset` | Only with `TAG_NAME`: applying the review tag to tagged photos |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/tedornitier/immich-pet-tagger
cd immich-pet-tagger
```

### 2. Configure docker-compose.yml

Edit the following values:

```yaml
environment:
  - IMMICH_URL=http://immich-server:2283     # how this container reaches Immich
  - IMMICH_API_KEY=your_api_key_here         # generate one in Immich: Account Settings → API Keys
  - IMMICH_EXTERNAL_URL=http://localhost:2283 # how your browser reaches Immich (for photo links)
```

**Same Docker host as Immich:** use the container name as the hostname (e.g. `http://immich-server:2283`) and keep the shared network section at the bottom of the file. Find your Immich network name with `docker network ls`.

**Immich on a separate machine:** use its IP or hostname instead (e.g. `http://192.168.1.100:2283`) and change `external: true` to `external: false` at the bottom of `docker-compose.yml`.

### 3. Start the container

The default configuration runs on CPU, which works for any machine (including ARM64 like Raspberry Pi or Apple Silicon) without extra setup.

```bash
docker compose up -d
docker compose logs -f   # watch startup logs
```

If you want GPU acceleration, see [GPU support](#gpu-support) before running.

The first time the app actually needs to detect or classify a photo (a scan, or a UI action like Find suggestions), it downloads the YOLO model (~6 MB) and CLIP model (~350 MB) and saves them to the /data volume. After that, they load from disk and no internet connection is needed. The container must have internet access for this first download.

The image is compatible with a read-only root filesystem (`read_only: true`): all writes (model caches and configuration included) go to the `/data` volume.

### 4. Open the UI

Go to **http://localhost:2287** in your browser.

The UI binds to `127.0.0.1` by default, so it is only reachable from the same machine. There is no authentication. To allow access from other devices or to use a different port, change the port binding in `docker-compose.yml`. Only the first number is the host port, the second (`8000`) must stay as-is:

```yaml
ports:
  - "0.0.0.0:2287:8000"    # accessible from other devices on your network
  - "127.0.0.1:9000:8000"  # or: serves on port 9000 instead
```

Do not expose this to the internet, or to a network you don't trust, without putting an authenticated reverse proxy in front of it.

Requests that can change something (anything but `GET`) are rejected with `403` when the browser sends them on behalf of another website, so a page open in the same browser cannot start scans or reset pets. Scripts and `curl` (no `Origin` header) are not affected. Behind a reverse proxy, keep the original `Host` header (nginx: `proxy_set_header Host $host;`). If your proxy rewrites it, current browsers still work, and for older ones set `TRUSTED_ORIGINS` to the address you open the UI with.

### Running under a subpath

Set `BASE_PATH` to the URL prefix your reverse proxy uses, e.g. `BASE_PATH=/pet-tagger` to serve the UI at `https://example.com/pet-tagger/`. The app then generates all its own links, API calls, and thumbnail URLs with that prefix — no response-body rewriting is needed. `BASE_PATH` must start with `/` and have no trailing slash; leave it unset for the default root-path deployment. `/health` stays at the root for container health checks.

Two proxy styles are supported: forwarding the full path unchanged, or stripping the prefix and sending `X-Forwarded-Prefix: /pet-tagger`.

**Traefik (strip prefix — `X-Forwarded-Prefix` is set automatically):**

```yaml
labels:
  - traefik.enable=true
  - traefik.http.routers.pet-tagger.rule=Host(`example.com`) && PathPrefix(`/pet-tagger`)
  - traefik.http.routers.pet-tagger.middlewares=pet-tagger-strip
  - traefik.http.middlewares.pet-tagger-strip.stripprefix.prefixes=/pet-tagger
```
Environment: `BASE_PATH=/pet-tagger`

**Caddy:**

```caddyfile
handle_path /pet-tagger/* {
    header_up X-Forwarded-Prefix /pet-tagger
    reverse_proxy 127.0.0.1:2287
}
```

**nginx:**

```nginx
location /pet-tagger/ {
    proxy_pass http://127.0.0.1:2287/;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Prefix /pet-tagger;
}
```

If your proxy forwards the full path without stripping it (e.g. Traefik with no `stripPrefix` middleware), no `X-Forwarded-Prefix` header is needed — `BASE_PATH` alone is sufficient.

## Updating

To update to a new version, pull the latest image and restart:

```bash
docker compose pull
docker compose up -d
```

---

## Getting started

Getting good results takes a few iterations. Start by adding a pet, building up references, and adding some negatives. Run a short test scan, review the results, refine, and repeat until you're satisfied. Then run the full backfill.

### Step 1: Add your pet

**Import from Immich**: use this if Immich already recognizes your pet as a person from its own face detection. This is ideal when the person in Immich contains only photos of that pet, for example if you tagged them manually and are confident the assignments are correct. The tagger does not remove or correct existing Immich face assignments, so any misidentified photos already tagged in Immich will stay tagged. If Immich's recognition was noisy, consider adding your pet manually instead.

1. Click **↓ Import from Immich** in the sidebar
2. Find and click your pet in the grid
3. Enter a short description (e.g. `orange tabby cat`) and an optional date range
4. Click **Import**. Up to 20 reference photos are imported automatically.

**Add manually**: use this if Immich doesn't know your pet yet.

1. Click **+ Add pet**, fill in the name, a short description (e.g. `black labrador dog`), and an optional date range
2. Click **Create**

The description is used by Immich's CLIP model to find the first batch of candidate photos. Keep it short: 2–4 descriptive keywords.

### Step 2: Add reference photos

References are what the classifier learns from. Quality matters more than quantity.

1. Select your pet in the sidebar and click **Find references**
2. Browse the results. They are ranked by visual similarity to your existing refs, or to your description if no refs exist yet.
3. Aim for 20–30 to start; results improve up to around 50. For each photo:
   - **Your pet's name** (one button per pet): clear, close-up shot, that pet is the only subject. If the photo shows another of your pets, click that pet's button instead.
   - **Ignore**: blurry, distant, another person or animal visible alongside your pet, or a look-alike that is not yours. Ignored photos won't appear again. You can see and restore them in **Ignored** in the sidebar.
   - **Not a pet**: photos that could confuse the classifier. Empty rooms, other species, ambiguous shots. Around 50 is enough.

If you already know a specific photo you want to use, click **Add manually** and paste the Immich photo URL or asset ID directly.

### Step 3: Add "not a pet" samples

These teach the classifier what not to tag: empty rooms, other animals of a different species, ambiguous shots with no clear subject. Without them, the classifier will tag almost anything.

1. Click **Not a pet** in the sidebar, then **Find candidates** to automatically surface more photos that might confuse the classifier
2. Select the relevant ones and click **Not a pet**
3. To add a specific photo directly, click **Add manually** and paste its Immich URL or asset ID


### Step 4: Run a test scan

Start with a recent date so the scan covers fewer photos, making it quicker to review and refine before committing to a full backfill.

1. In the scan panel at the bottom of the sidebar, set the **From** date 1–2 weeks back
2. Click **Scan** and wait for the results
3. If **Review N low confidence** appears in the results, click it to see photos the classifier identified as a match but wasn't fully confident about.
4. Go through them: add correctly identified ones as references, and click **Ignore** on the rest. Ignored photos won't appear in future results.

### Step 5: Iterate

Repeat steps 2–4 a couple of times. Each round of added references and negatives improves accuracy. Results typically stabilize after 2–3 iterations.

If you want a more precise read on accuracy than eyeballing the scan results, use **Tagging accuracy** (📊 icon in the sidebar, or `/accuracy.html`): it dry-runs classification over a date range and compares it against your existing Immich tags, showing recall and false-positive rates broken down by pet, photo/video, and detection confidence, and lets you test different thresholds without waiting for a real scan.

### Step 6: Run the full backfill

Once you're happy with the accuracy on the test window:

1. Set the scan date to the earliest date you want to tag. A good starting point is the date you got your pet.
2. Click **Scan** to process all photos in that range

A full backfill can take a while, especially on CPU. The sidebar shows how many photos are done (for example `212 / 409`) while it runs.

After that, the background poller runs every hour (`POLL_INTERVAL`) and tags new photos automatically. Your pets appear in Immich's **People** section.

---

## Support

I build and maintain Pet Tagger in my spare time. If it helped you get your pets into Immich, a ⭐ on the repo or an issue when something breaks (or could be better) helps a lot, honestly just as much as anything else.

If you'd also like to chip in, you can [sponsor me on GitHub](https://github.com/sponsors/tedornitier). It'll turn into cat food, they eat better than me 🐾

Want to contribute code? See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `IMMICH_URL` | `http://immich-server:2283` | Immich URL for container-to-container communication |
| `IMMICH_EXTERNAL_URL` | `http://localhost:2283` | Immich URL as seen from your browser, used for links |
| `IMMICH_API_KEY` | required | Immich API key |
| `TAG_NAME` | *(unset, `immich-pet-tagger` in docker-compose.yml)* | If set, this Immich tag is applied to every photo the tagger writes a face to (scans or enrolling a reference), giving you a review queue in Immich. Use `/` for a nested tag (e.g. `Pets/Review`), or remove the line to disable it. Created on first use, and removed from a photo again when its last pet face is removed. Removing it yourself in Immich is safe, Pet Tagger never reads it back. Not applied retroactively to photos tagged before it was enabled. |
| `POLL_INTERVAL` | `3600` | Seconds between background scans. Models are loaded only during a scan and unloaded afterward to save RAM. |
| `CLIP_MODEL_NAME` | `ViT-B-16` | CLIP model architecture, passed to `open_clip.create_model_and_transforms`. See [open_clip's pretrained list](https://github.com/mlfoundations/open_clip/blob/main/docs/pretrained.md) for valid combinations with `CLIP_PRETRAINED`. Larger models need more RAM/VRAM per `MODEL_WORKERS` thread. Embedding caches are namespaced per CLIP/YOLO model combo, so switching is safe and does not affect other models' cached data, but each new combo starts with a cold cache and re-embeds refs and assets on first use. |
| `CLIP_PRETRAINED` | `openai` | CLIP pretrained weights tag for `CLIP_MODEL_NAME`. |
| `YOLO_MODEL_NAME` | `yolov8n.pt` | YOLO detection model, passed to `ultralytics.YOLO`. Any Ultralytics-compatible weights file works (e.g. `yolov8s.pt`, `yolov8m.pt` for better accuracy at the cost of speed), as long as it's COCO-trained so the animal class IDs still line up. Larger models need more RAM/VRAM per `MODEL_WORKERS` thread. |
| `SCAN_WORKERS` | `MODEL_WORKERS × 32` (GPU) / `8` (CPU) | Concurrent thumbnail fetches. Auto-derived to keep GPU batches full. Override only if Immich feels slow during scans. |
| `MODEL_WORKERS` | `2` (GPU) / `1` (CPU) | Parallel YOLO and CLIP inference threads, on GPU and CPU alike. `2` is optimal for GPU; CPU defaults to `1` since a second worker just duplicates the models in RAM with no throughput gain. Values below `1` are treated as `1`. Replaces `GPU_WORKERS`, which is still read when `MODEL_WORKERS` is unset. |
| `YOLO_INPUT_SIZE` | `640` | YOLO detection resolution in pixels. Higher values improve detection of small animals at the cost of more memory and compute. Must be a multiple of 32. |
| `YOLO_BATCH_SIZE` | `32` | Max images per YOLO inference batch. Reduce if you hit GPU out-of-memory errors. |
| `CLIP_BATCH_SIZE` | `32` | Max images per CLIP embedding batch. Reduce if you hit GPU out-of-memory errors. |
| `EMBED_CACHE_SIZE` | `5000` | Max number of embeddings kept in the in-memory LRU cache. Older entries are evicted when the limit is reached. |
| `THRESHOLD` | `0.8` | Min confidence (0–1) to tag a photo, when YOLO found a real crop. |
| `THRESHOLD_FALLBACK` | same as `THRESHOLD` (`0.85` in docker-compose.yml) | Min confidence (0–1) to tag a photo when YOLO found nothing and the whole image was classified instead of a crop. This fallback is a noisier signal than a real crop, so raising it above `THRESHOLD` trades a bit of recall for fewer false positives. |
| `YOLO_CONF` | `0.25` (`0.2` in docker-compose.yml) | Min YOLO detection confidence (0–1) to count as a real crop. Lower catches more (small, turned-away, or partially visible pets) but crops get noisier. Below this, tagging falls back to embedding the whole photo instead of a crop. |
| `IOU_THRESHOLD` | `0.7` | YOLO's NMS IoU threshold (0–1). Overlapping detections whose boxes overlap more than this fraction are merged into one. Lower this if two cuddling/overlapping pets in the same photo are being collapsed into a single detection. |
| `LONG_REQUEST_TIMEOUT` | `120` | Max seconds for CPU-heavy UI requests (Find missed, Find candidates, Find references). Responses stream keepalive bytes so browsers do not drop idle connections. |
| `TRUSTED_ORIGINS` | *(unset)* | Comma-separated origins (e.g. `https://pets.example.com`) that may send state-changing requests in addition to the UI's own address. Only needed behind a reverse proxy that rewrites the `Host` header, for browsers that do not send `Sec-Fetch-Site`. |
| `BASE_PATH` | *(unset)* | URL prefix when serving the app under a subpath (e.g. `/pet-tagger` for `https://example.com/pet-tagger/`). Leading slash, no trailing slash. See [Running under a subpath](#running-under-a-subpath). |

---

## GPU support

The default setup runs on CPU and requires no extra configuration. A GPU makes scans significantly faster but requires additional setup. Pre-built images are published for CPU (AMD64 and ARM64), NVIDIA (AMD64), and AMD/ROCm (AMD64).

**NVIDIA GPU:** install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on your host, then in `docker-compose.yml`:
1. Change the image tag to `:latest` (default) or `:cuda-legacy` (Maxwell/Pascal/Volta, see below)
2. Uncomment the `deploy:` section

```yaml
image: ghcr.io/tedornitier/immich-pet-tagger:latest
```

The `:latest` image ships PyTorch's CUDA 12.8 wheels and supports Turing, Ampere, Ada Lovelace, Hopper, and Blackwell GPUs (compute capability 7.5–12.0, e.g. RTX 20xx/30xx/40xx/50xx, Tesla T4/A100/H100). Pascal and older are not covered, see the legacy tag.

**NVIDIA legacy GPU (`:cuda-legacy`):** for Maxwell, Pascal, and Volta cards (GTX 9xx/10xx, Tesla P100/V100, compute capability 5.0–7.0). Same setup as above but use the `:cuda-legacy` tag instead:

```yaml
image: ghcr.io/tedornitier/immich-pet-tagger:cuda-legacy
```

This variant uses PyTorch's CUDA 12.6 wheels, which still include kernels for `sm_50` through `sm_90` but drop Blackwell (`sm_100`/`sm_120`). If you see `CUDA error: no kernel image is available for execution on the device` with `:latest` on an NVIDIA card, switch to this tag.

**AMD GPU:** install ROCm drivers, then in `docker-compose.yml`:
1. Change the image tag to `:rocm`
2. Uncomment the `deploy:` section and change the driver to `amdgpu`

```yaml
image: ghcr.io/tedornitier/immich-pet-tagger:rocm
```
```yaml
driver: amdgpu
```

CPU-only works fine for most home libraries. Expect roughly 10x slower processing compared to GPU.

---

## Bigger models (optional)

The default models (`YOLO_MODEL_NAME=yolov8n.pt`, `CLIP_MODEL_NAME=ViT-B-16`/`CLIP_PRETRAINED=openai`) are chosen to run comfortably on CPU, including low-power hardware like a Raspberry Pi. If you have GPU headroom and want to trade resources for accuracy, `YOLO_MODEL_NAME=yolov8s.pt` with `CLIP_MODEL_NAME=ViT-L-14`/`CLIP_PRETRAINED=openai` measured ~40% fewer missed tags and ~13% fewer false positives than the defaults on my own library (96% tagging accuracy at a 1.4% false-positive rate). This is opt-in, not the shipped default, for two reasons:

- `ViT-L-14` is roughly 4x the parameters/compute of the default `ViT-B-16`, and needs a larger download (~900MB vs ~350MB) plus more RAM/VRAM per `MODEL_WORKERS` thread. That conflicts with the project's CPU-friendly default.
- The accuracy gain was measured on one library with several hundred reference photos per pet. A classifier with very few refs may not benefit as much from the larger embedding space, since there's less data to fit a good decision boundary with.

If you want to try it, set in `docker-compose.yml`:

```yaml
- YOLO_MODEL_NAME=yolov8s.pt
- CLIP_MODEL_NAME=ViT-L-14
- CLIP_PRETRAINED=openai
```

Switching is safe and reversible (see `CLIP_MODEL_NAME` above). Use **Tagging accuracy** (📊 icon in the sidebar, or `/accuracy.html`) to compare recall/false-positive rates against your current setup before committing to the switch on a full scan.

## Limitations

- **YOLO fallback**: when no animals are detected by YOLO, the full image is classified as a whole and only one pet can be tagged per photo
- **Polling only**: photos are processed on the next poll cycle (default every hour), not instantly

## Troubleshooting

**Pet not appearing in Immich after enrollment**
Immich only shows people with at least one face assigned. Add at least one reference photo and wait for a poll cycle.

**Low accuracy / wrong pet tagged**
Add more reference photos and more "not a pet" samples, or raise `THRESHOLD` in `docker-compose.yml`. Use **Tagging accuracy** to pick a value.

**Container can't reach Immich**
Make sure the network name in `docker-compose.yml` matches the output of `docker network ls`.

**Thumbnail proxy returns 401**
Your API key is missing `asset.view` permission.
