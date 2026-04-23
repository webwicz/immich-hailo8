# Immich Machine Learning - Hailo-8 NPU Backend

This service acts as a drop-in replacement native Machine Learning backend for [Immich](https://github.com/immich-app/immich), completely offloading heavy Facial Recognition and Smart Search (CLIP) inference to the blazing fast Hailo-8 (or Hailo-8L) NPU PCIe accelerator.

Designed on and highly recommended for **Raspberry Pi 5 with a Hailo-8 Pi Hat**.

## ✨ Features
* Native REST API gateway that fully mimics Immich's expected `/predict` webhook payload.
* Implements Hailo's `lifespan` VDevice contexts to properly lock and free NPU memory.
* Bypass of the known Node-PG driver bug (contingent JSON `dumps` string array conversions).
* Lightning fast asynchronous routing for both Face Detections (SCRFD), Face Recognition (ArcFace), and Smart Search (CLIP).

---

## 🚀 Setup & Installation

**1. Clone the repository and setup dependencies**
```bash
git clone https://github.com/yourusername/immich_hailo8.git
cd immich_hailo8

# Note: The Hailo RT SDK (pyhailort) must be installed globally or available in your site-packages
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Prepare your `.hef` Models**
Because distribution of compiled Hailo binaries may conflict with their terms, you must compile your own `.hef` vision models using the Hailo Model Zoo Dataflow Compiler (DFC) on an x86 machine.

Place the final compiled files in the `./models/` directory:
*   `models/face_detection.hef` (Tested with SCRFD 10G)
*   `models/face_embedding.hef` (Tested with ArcFace)
*   `models/clip.hef` (Tested with `clip_vit_b_32` or `tinyclip`)

**3. Install the Systemd Service** *(Optional but recommended)*
```bash
sudo cp face-ml.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now face-ml
```

**4. Link Immich**
Go to your **Immich Admin Settings -> Machine Learning** and point the desired ML task URLs to your Raspberry Pi: `http://<YOUR_PI_IP>:3003`. 

*(Tip: You can use Hailo for Facial Recognition and leave Smart Search pointing to your CPU container if you do not wish to compile a CLIP HEF!)*

---

## 🚦 Known Limitations & Quirks

*   **No pre-compiled HEFs provided:** Due to varying NPU architectures (Hailo-8 vs Hailo-8L) and licensing limits, you *must* compile your own representations of SCRFD, ArcFace, and CLIP using the `hailomz` compiler on an Ubuntu x86 host.
*   **Hardcoded Post-Processing Bounds:** The strides and anchors for bounding box math (`8, 16, 32` strides) in `run_face_detection` are strictly tailored for `scrfd_10g`. If you swap architectures (e.g. YOLOv5_Face), the bounding box decoding math at the end of the inference run will break and needs adjustment.
*   **Smart Search (CLIP) Optional Fallback:** If `clip.hef` is not present, Immich's `clip` request simply returns `null`. This prevents backend server crashes but will abort Smart Search jobs gracefully in Immich.
*   **JSON Array Postgres Bug Workaround:** To prevent Immich's NodeJS PG parser from truncating float arrays and throwing `violates not-null constraint`, the ArcFace outputs are packaged as serialized Strings `json.dumps(embedding)`.

---

## 📝 TODOs for Future Contributors

- [ ] **Dynamic Anchor Decoding:** Refactor `run_face_detection()` to read the strides and config dynamically rather than hardcoding convolution layer outputs (`conv41`, `conv49`, etc.).
- [ ] **Dockerization:** Package this into a multi-stage Docker container built from the base HailoRT images for easier deployment on x86 machines with PCIe Hailo cards.
- [ ] **Multi-Device Support:** Add pooling support to scale inference across multiple Hailo NPUs in parallel.
- [ ] **Automated Model Fetching:** Potentially write a helper script to interact with the Hailo Model Zoo directly (if compliant with licensing).
- [ ] **Add Async Batch Processing:** Accumulate rapid sequential requests into a single batch dimension inference request to max out the NPU FPS pipelines.

---
*Created for the self-hosted and Immich community.*
- If HEF files are missing, the service will return 500 error.