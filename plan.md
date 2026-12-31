# Research & Implementation Plan: WiFi CSI Joint Action Recognition & 3D Mesh Reconstruction

> **สถานะเอกสาร:** Draft v1 (โครงร่างเริ่มต้น — รอปรับแก้เพิ่มเติมเมื่อได้รายละเอียด Dataset และฮาร์ดแวร์)
> **เอกสารอ้างอิงในโปรเจกต์:**
> - [DensePose From WiFi](./docs/researchPaper/densepose.pdf)
> - [PGGCN Summary (Skeleton-based Action Recognition)](./docs/researchPaper/skeleton-based-action-recognition-summary.md)

---

## 1. เป้าหมายของระบบ (Objective)

พัฒนาโมเดลแบบ **Cross-Modal Multi-Task** สำหรับการรับรู้มนุษย์ผ่านสัญญาณ WiFi CSI โดยมีเงื่อนไขหลักดังนี้:
- **ตอนฝึกสอน (Training):** ใช้ข้อมูล WiFi CSI ควบคู่กับข้อมูลจากกล้อง (MediaPipe 3D Skeleton และ/หรือ 3D Mesh Ground Truth) เพื่อถ่ายทอดความรู้เชิงโครงสร้างร่างกาย (Cross-Modal Supervision & Knowledge Distillation)
- **ตอนใช้งานจริง (Inference):** รับอินพุตเพียง **WiFi CSI อย่างเดียว** (ไม่ต้องใช้กล้อง) และสามารถทำนายผลลัพธ์พร้อมกัน 2 อย่าง:
  1. **Action Classification:** จำแนกท่าทางของมนุษย์
  2. **3D Human Mesh Reconstruction:** สร้างโมเดล 3D Mesh ของร่างกายมนุษย์

---

## 2. แนวทางการเตรียม Ground Truth สำหรับ 3D Mesh (Design Options)

เนื่องจาก **MediaPipe Pose** ให้เฉพาะพิกัดโครงกระดูก 3 มิติ (33 landmarks: $x, y, z$) ไม่ได้ให้พื้นผิว 3D Mesh โดยตรง และค่าแกน $z$ จากกล้องเดี่ยวมักมีความคลาดเคลื่อน จึงแบ่งแนวทางการสร้าง 3D Mesh Supervision ออกเป็น 3 ทางเลือก:

| แนวทาง | วิธีการเตรียม Ground Truth (ตอน Train) | ข้อดี | ข้อจำกัด |
| :--- | :--- | :--- | :--- |
| **Option A: SMPL Supervision (แนะนำหลัก)** | สกัดพารามิเตอร์ **SMPL** ($\theta$ pose, $\beta$ shape, $t$ translation) จากวิดีโอ RGB ด้วยโมเดล เช่น HMR 2.0 (4D-Humans), ROMP หรือ CLIFF (สามารถใช้ร่วมกับ MediaPipe skeleton ได้) | ได้ทั้ง **3D Mesh (6,890 vertices)** และ **3D Joints** ที่สอดคล้องทางกายวิภาคจาก SMPL layer เดียวกัน | ต้องมีวิดีโอ RGB ต้นฉบับเพื่อรัน SMPL estimator |
| **Option B: MediaPipe Skeleton → IK / SMPL Fitting** | เทรนโมเดลทำนาย 3D Skeleton ตาม MediaPipe แล้วใช้ Inverse Kinematics (IK) หรือโมเดลตัวเล็ก lift เป็นพารามิเตอร์ SMPL | ใช้งานได้แม้มีแค่ไฟล์พิกัด MediaPipe ที่สกัดไว้แล้ว | รูปทรงลำตัวและการหมุนรอบแกน (twist) แม่นน้อยกว่า Option A และไวต่อ noise แกน $z$ ของ MediaPipe |
| **Option C: DensePose IUV (แนว `densepose.pdf`)** | ใช้ Image DensePose เป็น Teacher ทำนาย IUV map (24 body parts) แล้ว lift เป็น 3D surface | รองรับหลายคนในฉากได้ดี (multi-person) | ไม่ใช่ parametric 3D mesh โดยตรง และสถาปัตยกรรมหนักกว่า |

---

## 3. สถาปัตยกรรมที่เสนอ (Proposed Architecture)

ใช้โครงสร้าง **Shared CSI Backbone + Cross-Modal Teacher–Student Distillation + Dual Heads** เพื่อหลีกเลี่ยงปัญหา Error Propagation (ซึ่งจะเกิดขึ้นหากใช้ `CSI → Skeleton → Action` แบบต่ออนุกรมล้วนๆ แล้ว Skeleton จาก WiFi มี jitter/noise สูง)

```mermaid
flowchart LR
    subgraph Train["Training Only (Camera / Teacher)"]
        VID["RGB Video"] --> GT["MediaPipe / SMPL Estimator<br/>(3D Skeleton + SMPL θ, β, t)"]
        GT --> T["Teacher Model<br/>(PGGCN บน 3D Skeleton จริง)"]
    end

    subgraph Infer["Inference Pipeline (WiFi CSI Only)"]
        CSI["Raw WiFi CSI<br/>(Amplitude + Sanitized Phase)"] --> ENC["Spatio-Temporal CSI Backbone<br/>(Modality Translation / CNN-Transformer)"]
        ENC --> F["Shared Latent Feature F_csi"]

        F --> MHEAD["Head 1: 3D Mesh Regressor<br/>ทำนาย SMPL (θ, β, t)"]
        MHEAD --> SMPL["Differentiable SMPL Layer<br/>(Frozen)"]
        SMPL --> MESH["Output 1: 3D Mesh<br/>(Vertices & Faces)"]
        SMPL --> J3D["Predicted 3D Joints"]

        J3D --> SKEL["Skeleton Action Branch<br/>(PGGCN: PGC + GAR + MS-TC)"]
        F --> FUSE["Cross-Branch Feature Fusion"]
        SKEL --> FUSE
        FUSE --> ACT["Output 2: Action Class"]
    end

    T -. "Feature / Logit Distillation (L_kd)" .-> F
    GT -. "Mesh + Joint Supervision (L_mesh, L_joint)" .-> SMPL
```

### รายละเอียดแต่ละองค์ประกอบ

1. **CSI Preprocessing & Phase Sanitization**
   - สกัดทั้ง **Amplitude** และ **Phase** จากข้อมูล CSI เชิงซ้อน
   - ทำ **Phase Sanitization** (อ้างอิง Section 3.1 ของ `densepose.pdf`):
     1. Phase Unwrapping (แก้การกระโดดช่วง $-\pi$ ถึง $\pi$)
     2. Median & Uniform Filtering (ตัด outlier ทั้งแกนเวลาและความถี่)
     3. Linear Fitting (กำจัด random phase offset/drift)
   - จัดกลุ่มแพ็กเก็ต CSI ให้ซิงก์กับเฟรมเวลาของกล้อง/MediaPipe (เช่น Sliding Window ของ $W$ packets ต่อ 1 เฟรม และเรียงต่อกันเป็น sequence ความยาว $T$ เฟรม)

2. **Shared Spatio-Temporal CSI Backbone**
   - แยก branch รับ Amplitude และ Sanitized Phase แล้ว fusion เข้าสู่ latent space (อ้างอิงแนวคิด Modality Translation จาก `densepose.pdf`)
   - ใช้ Spatial-Temporal Encoder (เช่น Multi-Scale 1D/2D Conv, ResNet, หรือ Conformer/Transformer) สกัด feature $F_{csi}$ ที่มีบริบททั้งแกน subcarrier/antenna และแกนเวลา $T$

3. **Head 1: 3D Mesh Reconstruction Branch**
   - ทำนายพารามิเตอร์ SMPL แบบรายเฟรม $(\hat{\theta}_t, \hat{\beta}, \hat{t}_t)$ (หรือทำนาย 3D Joints แล้วผ่าน IK/Lifter ในกรณีเลือก Option B)
   - ส่งผ่าน **Differentiable SMPL Layer** (freeze น้ำหนัก) เพื่อสร้าง:
     - 3D Mesh Vertices $\hat{V} \in \mathbb{R}^{T \times 6890 \times 3}$
     - 3D Skeleton Joints $\hat{J}_{3D} \in \mathbb{R}^{T \times N \times 3}$

4. **Head 2: Action Classification Branch (ต่อยอดจาก PGGCN)**
   - **Skeleton Path:** นำ 3D Joints $\hat{J}_{3D}$ ที่ทำนายได้ส่งเข้า **PGGCN** (Prototype-guided Graph Construction + Group Attention Refinement) เพื่อจับความสัมพันธ์เชิงโครงสร้างระหว่างข้อต่อ
   - **Direct CSI Path & Fusion:** ผสาน feature จาก PGGCN เข้ากับ $F_{csi}$ โดยตรง (เช่น Gated Fusion หรือ Cross-Attention) ก่อนส่งเข้า Classifier เพื่อให้โมเดลยังจำแนกท่าทางได้แม่นแม้พิกัดข้อต่อที่ประมาณจาก WiFi จะมี noise

5. **Cross-Modal Teacher–Student Distillation (เฉพาะตอน Train)**
   - ฝึก **Teacher Network** (เช่น PGGCN บน MediaPipe/SMPL 3D Skeleton จริง) จนลู่เข้าแล้ว freeze น้ำหนัก
   - บังคับให้ Student (CSI Backbone + Action Head) เลียนแบบทั้ง intermediate feature และ prediction logits ของ Teacher เพื่อช่วยให้ CSI เรียนรู้ตัวแทนท่าทางมนุษย์และลดการ overfit สภาพแวดล้อมห้อง

---

## 4. ฟังก์ชันสูญเสีย (Multi-Task Loss Formulation)

$$\mathcal{L}_{total} = \mathcal{L}_{action} + \lambda_{mesh}\mathcal{L}_{mesh} + \lambda_{joint}\mathcal{L}_{joint} + \lambda_{kd}\mathcal{L}_{KD} + \lambda_{smooth}\mathcal{L}_{smooth}$$

- **$\mathcal{L}_{action}$:** Cross-Entropy Loss สำหรับจำแนกคลาสท่าทาง
- **$\mathcal{L}_{mesh}$:** Loss บนพารามิเตอร์ SMPL ($\theta, \beta$) และ/หรือ 3D Vertex Error ($\|\hat{V} - V\|_1$)
- **$\mathcal{L}_{joint}$:** 3D Joint Position Error (MPJPE / L1 / Smooth L1) เทียบกับ MediaPipe หรือ SMPL joints
- **$\mathcal{L}_{KD}$:** Knowledge Distillation Loss (KL-Divergence ของ logits + MSE/Cosine alignment ของ feature map จาก Teacher)
- **$\mathcal{L}_{smooth}$:** Temporal Smoothness Loss บนความเร็ว ($\Delta \hat{J}_t$) และความเร่ง ($\Delta^2 \hat{J}_t$) เพื่อลดอาการสั่น (jitter) ของ 3D Mesh

> **กลยุทธ์การเทรนแบบ Multi-Stage (แนะนำ):**
> 1. **Stage 1:** เทรน Teacher (PGGCN) บน Ground-Truth 3D Skeleton ให้ได้ baseline accuracy
> 2. **Stage 2:** Pre-train CSI Backbone + 3D Mesh Head (และ Feature Distillation) ให้ทำนายโครงร่าง 3 มิติได้เสถียรก่อน
> 3. **Stage 3:** Joint Fine-tuning ทุกส่วนพร้อมกัน (End-to-End Multi-Task) ด้วย $\mathcal{L}_{total}$

---

## 5. แผนการประเมินผลและการทดลอง (Evaluation & Ablation Plan)

### ตัวชี้วัด (Metrics)
- **Action Recognition:** Top-1 Accuracy, Macro F1-Score, Confusion Matrix
- **3D Pose & Mesh Reconstruction:**
  - **MPJPE** (Mean Per Joint Position Error, mm)
  - **PA-MPJPE** (Procrustes-Aligned MPJPE, mm)
  - **PVE / MVE** (Per-Vertex Error / Mean Vertex Error, mm — กรณีใช้ SMPL GT)
  - **Acceleration Error** (วัดความเนียนตามเวลาของ mesh)

### โปรโตคอลการแบ่งข้อมูล (Data Split — รอระบุตาม Dataset)
- In-domain (Random / Trial Split)
- **Cross-Subject** (ทดสอบกับบุคคลที่ไม่เคยเห็นตอนเทรน)
- **Cross-Environment / Cross-View** (ทดสอบความทนทานต่อการเปลี่ยนห้อง/ตำแหน่งวางเราเตอร์)

### Ablation Studies ที่ควรทำในงานวิจัย
1. Amplitude only vs. Amplitude + Sanitized Phase
2. Single-task (`CSI → Action` และ `CSI → 3D Mesh` แยกกัน) vs. Multi-task Joint Training
3. Cascaded (`CSI → Skeleton → PGGCN`) vs. Dual-Path Fusion (`PGGCN + F_csi`)
4. Without vs. With Cross-Modal Teacher–Student Distillation
5. Without vs. With Temporal Smoothness Loss

---

## 6. แผนการดำเนินงานเป็นระยะ (Implementation Roadmap)

- [ ] **Phase 1: Data & Ground Truth Pipeline**
  - ยืนยัน Dataset, รูปแบบ CSI tensor (จำนวน subcarriers, $T_x \times R_x$, sampling rate) และเวลา sync กับกล้อง
  - สรุปแนวทาง 3D Mesh GT (Option A / B / C) และสร้างสคริปต์ preprocess (Phase sanitization + windowing + skeleton/SMPL extraction)
- [ ] **Phase 2: Teacher & Baseline Models**
  - สร้าง Baseline 1: Skeleton-only Action Recognition (PGGCN บน GT skeleton) เพื่อใช้เป็น Teacher และ Upper-bound
  - สร้าง Baseline 2: CSI-only Action Recognition
  - สร้าง Baseline 3: CSI-only 3D Pose/Mesh Reconstruction
- [ ] **Phase 3: Unified Multi-Task Model**
  - พัฒนา Shared CSI Backbone + SMPL Mesh Head + PGGCN/Fusion Action Head + Distillation Loss
  - ทดลอง Multi-stage training และปรับจูน loss weights ($\lambda$)
- [ ] **Phase 4: Evaluation, Ablation & Visualization**
  - รัน Ablation studies และเปรียบเทียบกับ Baseline / SOTA
  - ทำ Visualization เรนเดอร์ 3D Mesh คู่กับ Action prediction และ Ground truth (วิดีโอ/ภาพเทียบเฟรมต่อเฟรม)

---

## 7. ข้อมูลที่รออัปเดตเพิ่มเติม (TBD / Open Questions)

*(ส่วนนี้สำหรับเติมข้อมูลเพื่อปรับแผนให้เจาะจงกับโปรเจกต์จริงในรอบถัดไป)*

- **Dataset:** `[TBD: ใช้ Public Dataset เช่น MM-Fi / WiPose หรือเก็บข้อมูลเอง?]`
- **WiFi Hardware & CSI Spec:** `[TBD: เช่น Intel 5300 / ESP32 / Nexmon, จำนวน Antenna Tx×Rx, Subcarriers, Sampling Rate (Hz)]`
- **Camera / Skeleton / Mesh Data ที่มีอยู่:** `[TBD: มีวิดีโอ RGB ต้นฉบับไหม หรือมีเฉพาะไฟล์ MediaPipe landmarks?]`
- **จำนวน Action Classes & จำนวนบุคคลในฉาก:** `[TBD: กี่ท่าทาง? Single-person หรือ Multi-person?]`
- **รูปแบบ 3D Mesh เป้าหมาย:** `[TBD: SMPL Mesh (.obj/vertices) หรือ DensePose IUV?]`
- **ทรัพยากรเครื่องเทรน (GPU / Framework):** `[TBD: PyTorch version, รุ่น GPU/VRAM]`
