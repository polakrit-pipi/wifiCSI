# Research & Implementation Plan: Lightweight Wi-Fi CSI Elderly Monitoring System (NRIIS 4875437)

> **สถานะเอกสาร:** v1 (แผนปฏิบัติการเชิงวิศวกรรม — ปรับลดความเสี่ยงจากข้อเสนอโครงการฉบับอนุมัติ)  
> **เอกสารอ้างอิง:**
> - [NRIIS Proposal Forms-79.pdf](./docs/NRIIS%20Proposal%20Forms-79.pdf) (โครงการรหัส `4875437`, ปีงบประมาณ 2570, งบ 550,000 บาท, ระยะเวลา 12 เดือน)
> - [Feasibility Analysis](./docs/feasibility-analysis.md) (การวิเคราะห์ความเป็นไปได้และจุดเสี่ยงทางเทคนิค)

---

## 1. เป้าหมายและตัวชี้วัดหลักของโครงการ (Objectives & KPIs)

พัฒนาต้นแบบระบบเฝ้าระวังผู้สูงอายุแบบไม่รุกล้ำความเป็นส่วนตัว (**Privacy-Preserving**) โดยใช้สัญญาณ **Wi-Fi CSI อย่างเดียวตอนใช้งานจริง** (ใช้กล้อง RGB เฉพาะตอน Train และตอน Calibration 7 วันแรกในบ้านใหม่) เพื่อทำนายโครงกระดูก 17 จุด, จำแนกกิจกรรมพื้นฐาน 4 ประเภท, ตรวจจับพฤติกรรมเสี่ยง 6 ประเภท และส่งการแจ้งเตือน 2 ระดับ (Early / Urgent Alert) พร้อม XAI Dashboard สำหรับแพทย์และพยาบาล

| หมวดหมู่ | ตัวชี้วัด (KPI ตาม Proposal) | แนวทางปฏิบัติให้บรรลุเป้าจริง |
| :--- | :--- | :--- |
| **Model Compression** | ขนาดโมเดลลดลง **≥ 50%** เทียบกับ TED-Net | 3D Conv + CBAM + Structured Pruning + INT8/FP16 |
| **Edge Latency** | **≤ 50 ms/frame** (≥ 20 FPS) | รัน Inference บน **Jetson Orin Nano Super (TensorRT)** *(ไม่รันบน CPU ของ RPi 5)* |
| **Pose Estimation** | **PCK(0.1) ≥ 75%** | เทรนด้วย Hard Keypoint Loss + MCAKD ร่วมกับ 7-Day Personal/Room Calibration |
| **Fall Detection** | **F1-Score ≥ 90%**, Urgent Sensitivity **≥ 95%** | Dual-Path Fusion (Direct CSI Doppler + Skeleton) + Multi-window Confirmation |
| **Risk Behaviors (6 ท่า)** | Accuracy เฉลี่ย **≥ 80%**, Pre-fall **≥ 85%** | แยก Pipeline ระหว่าง Dynamic (Gait/Hesitation/Pre-fall) และ Transition-Aware Static |
| **Reliability** | **Specificity ≥ 90%**, False Alarm **≤ 2 ครั้ง/วัน/บ้าน** | 4-Layer False Alarm Mitigation (Confidence + Temporal Voting + Cooldown + Human Fallback) |
| **Clinical & UX** | **Cohen's Kappa ≥ 0.70**, Satisfaction **≥ 4.0/5** | ประเมินร่วมกับแพทย์/พยาบาล รพ.รามาธิบดี (5–10 ท่าน) |
| **Outputs (12 เดือน)** | Prototype + Field Trial 12 บ้าน + DT 3 บ้าน + Policy Brief + **อนุสิทธิบัตร 1** + **Conf 1** + **Q1 Journal 1** | วางแผนคู่ขนานตั้งแต่เดือนที่ 1 + ส่ง Q1 แบบ Subscription (ลดค่า APC) |

---

## 2. สถาปัตยกรรมฮาร์ดแวร์และระบบ (Hardware & Edge Architecture)

> **การปรับแก้สำคัญจาก Proposal:** ยกเลิกการใช้ Wi-Fi ออนบอร์ดของ Raspberry Pi 5 (ที่เป็น `1×1 SISO` และไม่รองรับ `3×114` หรือ AoA) เปลี่ยนมาใช้ **ตัวรับ CSI แบบ 3 เสาอากาศ** ที่ตรงสเปกกับข้อมูล CBI และ MM-Fi และเตรียมชุดเก็บข้อมูลภาคสนาม **2–3 ชุด** เพื่อให้เก็บ Field Trial 12 ครัวเรือนแบบคู่ขนานได้ทันภายใน 12 เดือน

```mermaid
flowchart LR
    subgraph Home["บ้านพักอาศัยผู้สูงอายุ (1 ชุด / 1 ห้องหลัก)"]
        TX["Wi-Fi Transmitter<br/>(Router / Packet Injector)"] -. "Wi-Fi 5GHz (3×114 CSI)" .-> RX["3-Antenna CSI Sensor Node<br/>(Atheros 3×3 / Intel 5300 / AX210<br/>หรือ Asus RT-AC86U + Nexmon 3×3)"]
        CAM["Temporary RGB Camera<br/>(ติดเฉพาะ 7 วันแรก Calibration<br/>ถอดออกเมื่อใช้งานจริง)"] -. "Training / Calibration Only" .-> HUB
        RX -- "LAN / UDP CSI Stream" --> HUB["Edge AI Hub<br/>NVIDIA Jetson Orin Nano Super 8GB<br/>(TensorRT FP16/INT8, 67 TOPS)"]
    end

    subgraph Cloud["Cloud & Clinical Interface"]
        HUB -- "WebSocket / MQTT<br/>(Skeleton + Alert Events Only;<br/>No Raw Video/CSI)" --> API["Backend & Alert Engine<br/>(Escalation + History DB)"]
        API --> DASH["Clinician XAI Dashboard<br/>(2D/3D Skeleton + Risk Thresholds)"]
        API --> LINE["LINE Messaging API<br/>(ผู้สูงอายุ / ผู้ดูแล / พยาบาล)"]
    end
```

### สเปกฮาร์ดแวร์แนะนำ (เพื่อหลีกเลี่ยง Domain Mismatch)
1. **CSI Sensor Node (ต้องตรงกับ CBI):** ใช้ชิปเซ็ต 3 เสาอากาศที่ให้ข้อมูล `3×114` subcarriers (เช่น TP-Link N750 / Atheros AR9580, Intel AX210 + PicoScenes หรือ Router Broadcom 3×3 + Nexmon) ทำหน้าที่ดึงและส่ง raw CSI ผ่าน LAN เข้า Jetson
2. **Edge AI Hub:** **NVIDIA Jetson Orin Nano Super 8GB** รัน Preprocessing + Student Model (TensorRT) + Risk Behavior State Machine + Local Buffer (รองรับกรณีเน็ตหลุด)
3. **Calibration Kit (ชั่วคราว 7 วัน/บ้าน):** กล้อง RGB (เช่น USB/CSI Camera ต่อกับ Jetson หรือ RPi) รัน Pose Estimator (เช่น YOLOv8-Pose / RTMPose 17-keypoint COCO format) บน Edge แล้วบันทึกเฉพาะพิกัด Skeleton (ลบภาพวิดีโอทันทีเพื่อสอดคล้อง PDPA)

---

## 3. สถาปัตยกรรมโมเดล AI และ Knowledge Distillation (Corrected Architecture)

> **การปรับแก้สำคัญจาก Proposal:**
> 1. แยก **Pose KD** (Coordinate/Heatmap Regression) ออกจาก **Action/Behavior Soft Label KD** (Softmax KL-Divergence) เพื่อแก้ความขัดแย้งที่ TED-Net เป็น Pose model ไม่ใช่ Classifier
> 2. ใช้ **Hard Ground-Truth Loss ควบคู่กับ KD Loss** (ไม่ทิ้ง Hard Label) เพื่อให้ Student มีโอกาสทำ PCK สูงเทียบเท่าหรือใกล้เคียง Teacher
> 3. ใช้ **Dual-Path Fusion (Direct CSI Features + Skeleton)** สำหรับตรวจจับ 6 พฤติกรรมเสี่ยง แทนการคำนวณมุม 3° จาก 2D Skeleton เพียงอย่างเดียว

```mermaid
flowchart TB
    subgraph Prep["1. CSI Preprocessing (Room-Adaptive)"]
        RAW["Raw Wi-Fi CSI<br/>(3×114×T Complex)"] --> AMP["Amplitude & Sanitized Phase<br/>(Unwrap → Median/Uniform → Linear Fit)"]
        EMPTY["Empty-Room Reference CSI<br/>(เก็บตอนห้องว่าง 1-2 นาที)"] -. "Background Subtraction" .-> AMP
        AMP --> IN["Normalized CSI Tensor + Doppler/Variance Features"]
    end

    subgraph Teacher["2. Teacher Pipeline (Training Only — GPU Server)"]
        IN --> TED["TED-Net (Fine-tuned)<br/>CNN Encoder → Transformer (8h, 2L) → CNN Decoder"]
        TED --> T_FEAT["Intermediate Features (F_t)<br/>& Self-Attention Maps (A_t)"]
        TED --> T_POSE["Teacher 17-Keypoint Heatmaps / Coords"]
        T_POSE --> T_CLS["Teacher Behavior/Action Head<br/>(Soft Labels z_t)"]
    end

    subgraph Student["3. Student Pipeline (Edge Deployment — Jetson TensorRT)"]
        IN --> S_BACK["Lightweight Student Backbone<br/>3D Conv + CBAM + Temporal Pooling"]
        S_BACK --> S_FEAT["Student Latent Features (F_s)<br/>& CBAM Attention Maps (A_s)"]
        
        S_FEAT --> P_HEAD["Head 1: 17-Keypoint Pose Head<br/>(2D COCO Coords + Confidence)"]
        
        S_FEAT --> FUSE["Dual-Path Feature Fusion<br/>(Direct CSI/Doppler + Skeleton Sequence)"]
        P_HEAD --> FUSE
        
        FUSE --> ACT["Head 2: Activity & Risk Classifier<br/>(4 Basic + Dynamic Risk Behaviors)"]
        P_HEAD --> SM["Transition-Aware State Machine<br/>& 4-Layer False Alarm Filter"]
        ACT --> SM
        SM --> OUT["Final Output:<br/>2D/3D Skeleton + 3-Level Alerts + XAI"]
    end

    T_FEAT -. "Feature + Attention KD (L_feat, L_attn)" .-> S_FEAT
    T_POSE -. "Pose Heatmap/Coord KD (L_pose_kd)" .-> P_HEAD
    T_CLS -. "Soft Label KL-Div (L_soft)" .-> ACT
```

### แนวทางการตรวจจับ 6 พฤติกรรมเสี่ยง (แบ่งตามข้อจำกัดทางฟิสิกส์จริง)

| กลุ่มพฤติกรรม | พฤติกรรม | แนวทางวิศวกรรมที่ทำได้จริง |
| :--- | :--- | :--- |
| **Dynamic Behaviors** *(แม่นยำสูง — แกนหลัก)* | 1. **Fall** (ล้ม)<br>2. **Pre-fall / Balance Loss** (เดินเซ/เสียหลัก)<br>3. **Antalgic Gait** (เดินกะเผลก)<br>4. **Hesitation** (ชะงัก/ลังเล) | ใช้ **Dual-Path Fusion** (Doppler velocity, variance envelope, torso height drop, gait cycle asymmetry) ผสานกับลำดับ Skeleton 17 จุด; Pre-fall โฟกัสภาวะทรงตัวไม่มั่นคง/เดินเซสะสมก่อนล้ม |
| **Static / Contextual Behaviors** *(ต้องใช้ State Machine เสริม)* | 5. **Abdominal Guarding** (กุมท้อง ≥ 5 นาที)<br>6. **Antalgic Posture** (ยืนเอียงพิงกำแพง ≥ 10 นาที)<br>7. **Prolonged Phone Use** (คุยโทรศัพท์ ≥ 30 นาที + Hesitation) | ใช้ **Empty-Room Background Subtraction + Transition-Aware Tracking**: จับ *จังหวะเปลี่ยนท่า* (มี Doppler) ร่วมกับโซนในห้อง + ระยะเวลาหยุดนิ่งต่อเนื่อง + micro-motion/hesitation burst แทนการวัดมุม 3° แบบตายตัวจาก Skeleton ล้วน |

---

## 4. ฟังก์ชันสูญเสีย, การเทรน และการ Calibrate ข้ามห้อง

### 4.1 Multi-Component Adaptive Knowledge Distillation (MCAKD) Loss

$$\mathcal{L}_{total} = \mathcal{L}_{pose\_gt} + \mathcal{L}_{cls\_gt} + \gamma_1 \mathcal{L}_{pose\_kd} + \gamma_2 \mathcal{L}_{soft} + \gamma_3 \mathcal{L}_{attn} + \gamma_4 \mathcal{L}_{feat} + \lambda_{smooth}\mathcal{L}_{smooth}$$

- **$\mathcal{L}_{pose\_gt}$:** Smooth-L1 / Wing Loss บนพิกัด 17 Keypoints เทียบกับ Ground Truth จริง *(คงไว้เพื่อให้ Student ไม่ถูกจำกัดเพดานไว้ต่ำกว่า Teacher)*
- **$\mathcal{L}_{cls\_gt}$:** Weighted Cross-Entropy / Focal Loss สำหรับกิจกรรมพื้นฐานและพฤติกรรมเสี่ยง (แก้ปัญหา Class Imbalance)
- **$\mathcal{L}_{pose\_kd}$:** MSE / KL-Divergence บน 2D Gaussian Keypoint Heatmaps ระหว่าง Teacher และ Student
- **$\mathcal{L}_{soft}$:** KL-Divergence ด้วย Temperature $T$ บน Action/Behavior Logits (`Teacher Classifier → Student Classifier`)
- **$\mathcal{L}_{attn}$:** MSE ระหว่าง Self-Attention Maps ของ TED-Net กับ Spatial/Channel Attention Maps ของ CBAM (ผ่านตัวแปลงมิติ)
- **$\mathcal{L}_{feat}$:** MSE / Cosine Alignment ระหว่าง Intermediate Features ของ Teacher และ Student (ผ่าน 1×1 Conv Projection Layer)
- **$\mathcal{L}_{smooth}$:** Temporal Smoothness Loss บนความเร็ว/ความเร่งของข้อต่อ เพื่อลดอาการโครงกระดูกสั่น (Jitter)
- **Adaptive Weighting:** ปรับค่าน้ำหนัก $\gamma_1 \dots \gamma_4$ แบบ learnable (เช่น Homoscedastic Uncertainty Weighting) เพื่อป้องกันไม่ให้เทอมใดกลบเทอมอื่น

### 4.2 กลยุทธ์การจัดการชุดข้อมูล (Data Strategy — แก้ปัญหา Format ไม่ตรงกัน)
- **MM-Fi (`3×114`, 40 คน, มี 17-keypoint GT):** ใช้ Pre-train Teacher (TED-Net) และ Student Backbone เป็นฐานหลัก
- **CBI (`3×114`, 13 ครัวเรือน):** ใช้ Fine-tune Group Model และติดป้ายกำกับ 6 พฤติกรรมเสี่ยงร่วมกับทีมแพทย์รามาธิบดี *(แบ่งข้อมูลแบบ Cross-Subject / Leave-Subjects-Out ห้ามสุ่มปนคนเดียวกัน)*
- **WiMANS (`3×30`, Multi-user, ไม่มี 17-keypoint GT):** **ไม่นำมารวมเทรน Pose ตรงๆ** — ใช้แยกเฉพาะการฝึก Pre-training Encoder หรือโมดูล **Presence & Multi-Person Counting (ระดับ 1)** เพื่อป้องกันการทำลายพิกัด Skeleton

### 4.3 Two-Stage Training & 7-Day Cross-Room Calibration
1. **Stage 1 — Group Model (Offline บน GPU Server / Cloud):**
   - เทรน Teacher (TED-Net) บน MM-Fi → Fine-tune บน CBI (Cross-Subject)
   - เทรน Student (3D Conv + CBAM) ด้วย MCAKD → ทำ Structured Pruning + QAT/PTQ (INT8/FP16) → Export เป็น TensorRT Engine
2. **Stage 2 — 7-Day Room & Personal Calibration (เมื่อย้ายไปบ้านใหม่ทั้ง 12 หลัง):**
   - **วันที่ 0 (ติดตั้ง):** เก็บ Empty-Room CSI (2 นาที) + ตั้งกล้อง RGB ชั่วคราว (บันทึกเฉพาะพิกัด Skeleton 17 จุด ไม่เก็บภาพดิบ)
   - **วันที่ 1–5 (เก็บข้อมูล Baseline):** เก็บ CSI + Skeleton จากการใช้ชีวิตปกติ + ท่ามาตรฐานสั้นๆ (เดิน ยืน นั่ง ลุก)
   - **วันที่ 6 (Few-Shot Adaptation):** Freeze Backbone ส่วนต้น แล้ว Fine-tune เฉพาะ **BatchNorm/LayerNorm statistics + Personal Calibration Layer (Adapter / Last Layers)** ให้เข้ากับ Multipath ห้องใหม่และลายเดินของผู้สูงอายุคนนั้น (~10–20 นาทีบน Jetson หรือ Server)
   - **วันที่ 7 (ตรวจสอบ & ถอดกล้อง):** ทดสอบความแม่นเทียบกับกล้อง ถอดกล้องออก และเปิดใช้งานจริงแบบ Wi-Fi Only

---

## 5. แผนการสร้าง Digital Twin & ระบบแจ้งเตือน / XAI Dashboard

### 5.1 Digital Twin (Right-Sized Offline Geometry Twin — 3 บ้านนำร่อง)
- **ขอบเขตที่คุ้มค่าและทำได้จริง:**
  1. วัดขนาดห้องและตำแหน่งเฟอร์นิเจอร์หลักด้วย Laser Distance Meter + ภาพถ่ายอ้างอิง → ปั้นโมเดล 3D ใน **Blender** พร้อมกำหนดค่าวัสดุตามมาตรฐาน ITU-R
  2. รัน Ray Tracing ด้วย **NVIDIA Sionna** เพื่อสร้าง **Coverage Map / Signal Strength Map** สำหรับหา **Optimal Sensor Placement** (ลดจุดอับสัญญาณก่อนติดตั้งจริง)
  3. ใช้เป็น **Visual Sandbox** ประกอบการอธิบายตำแหน่งจุดอับและพฤติกรรมจำลองให้แพทย์ปรับ Risk Threshold
- **ขอบเขตที่ละไว้ (ลดความเสี่ยงเวลาไม่พอ):** ไม่ใช้ Sionna สร้าง Synthetic Dynamic 17-keypoint CSI เพื่อนำมาเทรนโมเดล (เพราะ Sim-to-Real gap สูง)

### 5.2 ระบบแจ้งเตือน 3 ระดับ & 4-Layer False Alarm Mitigation
- **ระดับ 1 (Observation):** บันทึก Log เงียบๆ (เช่น Hesitation เริ่มต้น, เดินช้าลง)
- **ระดับ 2 (Early Alert → ผู้สูงอายุ + ผู้ดูแล + แพทย์):** Pre-fall/Balance loss, Pain behaviors ที่ผ่านเกณฑ์เวลาต่อเนื่อง
- **ระดับ 3 (Urgent Alert → ผู้ดูแล + พยาบาล + แพทย์ ผ่าน LINE API + Dashboard):** Fall, นิ่งผิดปกติหลังล้ม, Prolonged Phone Use + Hesitation, Pre-fall ที่ไม่มีการตอบสนอง
- **4-Layer False Alarm Mitigation (เพื่อคุม ≤ 2 ครั้ง/วัน):**
  1. *Signal Quality / Multi-person Gate:* หาก SNR ต่ำหรือตรวจพบ ≥ 2 คนซ้อนทับ (Low Confidence) → ไม่ยิง Urgent Alert อัตโนมัติ แต่ส่งเข้า Human Review
  2. *Temporal Confirmation Window:* ต้องตรวจพบต่อเนื่องตามกรอบเวลา (เช่น Fall ต้องตามด้วยสภาพนอนนิ่ง ≥ 5–10 วินาที, Pain/Phone ต้องผ่าน Sliding Window Voting)
  3. *Cooldown & Deduplication:* ไม่ยิงแจ้งเตือนซ้ำซ้อนในเหตุการณ์เดิม
  4. *Clinician/Caregiver Feedback Loop:* ปุ่มยืนยัน True/False Alarm บน LINE/Dashboard เพื่อนำมาปรับ Threshold รายบุคคล

### 5.3 XAI Dashboard สำหรับบุคลากรทางการแพทย์
- แสดง **2D/3D Skeleton Real-time** (WebSocket, ~15–20 FPS) พร้อมโซนของห้อง
- แสดง **XAI Explanation แบบเข้าใจง่ายสำหรับแพทย์:**
  - ไฮไลต์ข้อต่อ/ส่วนร่างกายที่มีผลต่อการตัดสินใจ (Joint Importance / CBAM Attention projection)
  - กราฟแนวโน้มรายวัน/รายสัปดาห์ (Gait asymmetry, ความถี่ Hesitation, เวลาหยุดนิ่ง)
  - คำอธิบายภาษาไทยเชิงกฎ+ความมั่นใจ (เช่น *"ตรวจพบความไม่สมมาตรของก้าวเดิน 24% ต่อเนื่อง 7 ก้าว — ความมั่นใจ 87%"*)
- ฟังก์ชันปรับ **Personal Risk Threshold** รายผู้ป่วย และ Export ประวัติพฤติกรรม

---

## 6. แผนการประเมินผลและการทดลองทางสถิติ (Evaluation & Q1 Benchmark Plan)

### 6.1 โปรโตคอลการแบ่งข้อมูล (Strict Anti-Leakage)
1. **Cross-Subject Validation (บน CBI 13 คน + MM-Fi):** ใช้ 5-Fold Subject-Disjoint Cross-Validation (ห้ามคนเดียวกันอยู่ทั้ง Train และ Test)
2. **Cross-Home / Unseen Field Trial (12 ครัวเรือนใหม่):** เปรียบเทียบ **Zero-Shot Group Model** vs **7-Day Calibrated Personalized Model** บนบ้านที่ไม่เคยเห็นมาก่อน

### 6.2 การทดสอบทางสถิติ (ปรับให้ผ่านมาตรฐาน Q1)
- **Student vs Teacher Equivalence:** ใช้ **Non-inferiority Test / TOST (Two One-Sided Tests)** ด้วย margin $\delta = 2\%$ (แทน Paired t-test ที่หวัง $p \ge 0.05$)
- **Before vs After Personal Calibration (12 บ้าน):** ใช้ Paired t-test / Wilcoxon Signed-Rank Test ($p < 0.05$) เพื่อพิสูจน์ว่า Two-Stage Adaptation เพิ่มความแม่นยำอย่างมีนัยสำคัญ
- **Clinical Agreement:** คำนวณ **Cohen's Kappa** เทียบระหว่างระบบกับแพทย์/นักกายภาพบำบัด (เป้า $\kappa \ge 0.70$)

### 6.3 Ablation Studies (เตรียมข้อมูลสำหรับเปเปอร์ Q1)
1. **Preprocessing:** Raw Amplitude vs Amplitude + Sanitized Phase vs + Empty-Room Background Subtraction
2. **Distillation:** Hard Label Only vs Single-Component KD vs Full MCAKD (Pose + Soft + Attention + Feature)
3. **Behavior Detection:** Skeleton-Only (Rule-based) vs CSI-Only vs Dual-Path Fusion (CSI + Skeleton + State Machine)
4. **Compression:** FP32 PyTorch vs FP16 TensorRT vs INT8 Pruned+Quantized (วัด Size, Latency, Power, PCK drop)
5. **Generalization:** Zero-Shot Group Model vs 7-Day Personal Calibration ใน 12 บ้านใหม่

---

## 7. แผนการดำเนินงานรายเดือน (12-Month Implementation Roadmap)

### ระยะที่ 1: เดือนที่ 1–3 — ปลดล็อกคอขวดข้อมูล, ฮาร์ดแวร์, IRB และ Teacher Model
- [ ] **เดือน 1 (Critical Gate):**
  - ตรวจสอบไฟล์ข้อมูลดิบ CBI (13 บ้าน): ยืนยันสเปก CSI (`3×114`), frame sync กับ 17 keypoints และนับจำนวนตัวอย่างจริงของ 6 พฤติกรรมเสี่ยง
  - **ยื่นขอจริยธรรมการวิจัยในมนุษย์ (IRB/EC)** สำหรับ Field Trial 12 ครัวเรือน (รวมการติดกล้อง RGB ชั่วคราว 7 วัน) ทันที
  - ทดสอบและจัดซื้อฮาร์ดแวร์ **CSI 3 เสา + Jetson Orin Nano Super** จำนวน 2–3 ชุด (สำหรับเก็บข้อมูลคู่ขนาน)
- [ ] **เดือน 2:**
  - ทำความสะอาดข้อมูล CBI + เตรียม MM-Fi (`3×114`) + จัดประชุมกับทีมแพทย์รามาธิบดีเพื่อกำหนด Clinical Labeling Protocol (6 พฤติกรรมเสี่ยง)
  - พัฒนา Preprocessing Pipeline (Phase Sanitization + Empty-Room Subtraction + Cross-Subject Split)
- [ ] **เดือน 3:**
  - Pre-train & Fine-tune **TED-Net (Teacher Model)** บน MM-Fi + CBI
  - สร้าง Baseline เปรียบเทียบ (CNN-only, MobileNet-3D, Skeleton-only) และเริ่มสร้าง Digital Twin 3 บ้านนำร่อง (Blender + Sionna Coverage Map)

### ระยะที่ 2: เดือนที่ 4–6 — Student Model (MCAKD), Compression และต้นแบบ Edge/Dashboard
- [ ] **เดือน 4:**
  - พัฒนา **Student Model (3D Conv + CBAM)** + **MCAKD Loss** (Pose + Soft + Attention + Feature)
  - พัฒนา **Dual-Path Risk Behavior Engine** + **4-Layer False Alarm Mitigation**
- [ ] **เดือน 5:**
  - ทำ Structured Pruning + INT8/FP16 Quantization + แปลงเป็น **TensorRT** บน Jetson Orin Nano Super
  - Benchmark Size (≤ 50%), Latency (≤ 50 ms/frame), PCK(0.1) และรัน Ablation Studies ชุดแรก
- [ ] **เดือน 6:**
  - พัฒนา **7-Day Calibration Pipeline** (Auto-extract 17 keypoints จากกล้องชั่วคราว + Few-shot Adapter fine-tuning)
  - พัฒนา **XAI Web Dashboard + LINE Alert API** เวอร์ชัน Alpha และทดสอบ End-to-End ในห้องแล็บ (Dry Run ก่อนลงบ้านจริง)
  - เตรียมร่างคำขอ **อนุสิทธิบัตร** (ยื่นประสานงานกับกองบริหารงานวิจัย/TLO มหิดล)

### ระยะที่ 3: เดือนที่ 7–10 — Field Trial 12 ครัวเรือน, ประเมินทางคลินิก และ Usability Test
- [ ] **เดือน 7–9 (Parallel Field Trial):**
  - ลงพื้นที่ติดตั้งชุดต้นแบบ **2–3 ชุดคู่ขนาน** ใน **12 ครัวเรือนใหม่** (รอบละ 2–3 บ้าน × 10 วันรวมติดตั้ง/เก็บคืน → ครบ 12 บ้านภายใน ~2 เดือน)
  - เก็บผลเปรียบเทียบ **Group Model (Zero-shot) vs Calibrated Model (หลัง 7 วัน)** + วัด False Alarm Rate จริง (เป้า ≤ 2 ครั้ง/วัน)
  - ปรับเทียบ Digital Twin 3 บ้านนำร่องเทียบกับสัญญาณ CSI จริง
- [ ] **เดือน 10:**
  - ประเมินความสอดคล้องทางคลินิก (**Cohen's Kappa**) และทำ **Usability Testing** ของ XAI Dashboard กับแพทย์/พยาบาล 5–10 ท่าน (เป้า ≥ 4.0/5)
  - รัน 5-Fold Cross-Subject Validation + **Non-inferiority TOST** + สรุปตารางผลลัพธ์ทั้งหมด

### ระยะที่ 4: เดือนที่ 11–12 — เผยแพร่ผลงานวิชาการ, ทรัพย์สินทางปัญญา และปิดโครงการ
- [ ] **เดือน 11:**
  - เขียนและส่งบทความ **International Conference (1 เรื่อง)** และร่างเต็ม **Q1 Journal (1 เรื่อง)** *(แนะนำวารสารกลุ่ม Subscription ไม่มีค่า APC เช่น IEEE IoT Journal, IEEE Sensors Journal, IEEE JBHI)*
  - ยื่นจด **อนุสิทธิบัตร (1 ฉบับ)** + จัดทำคู่มือการใช้งาน 2 เล่ม (ผู้ดูแล / บุคลากรทางการแพทย์)
- [ ] **เดือน 12:**
  - ส่ง **Q1 Journal** (สถานะ Submitted / Under Review)
  - จัดทำ **Policy Brief** (สำหรับ อปท. และ สธ.) + **รายงานวิจัยฉบับสมบูรณ์** ส่ง วช.

---

## 8. ข้อมูลที่ต้องยืนยันเร่งด่วนก่อนเริ่มลงมือ (TBD / Go–No-Go Checklist)

*(เติมข้อมูลในส่วนนี้เมื่อตรวจสอบกับทีมโครงการ CBI และ รพ.รามาธิบดีเรียบร้อยแล้ว)*

- **ฮาร์ดแวร์ CSI จริงของโครงการ CBI:** `[TBD: รุ่น Router / Wi-Fi Card ที่ CBI ใช้เก็บข้อมูล 3×114 คือรุ่นใด? (เช่น TP-Link N750 / Intel 5300 / AX210 / Asus RT-AC86U)]`
- **สถานะข้อมูล CBI (13 ครัวเรือน):** `[TBD: เก็บครบแล้วกี่บ้าน? มีไฟล์ CSI + 17 keypoints sync พร้อมใช้แล้วหรือไม่? มีตัวอย่างของ 6 พฤติกรรมเสี่ยงจริงกี่คลิป?]`
- **สถานะ IRB/EC:** `[TBD: โครงการ CBI มีใบรับรองจริยธรรมที่ครอบคลุม Secondary Data Analysis แล้วหรือไม่? และเริ่มร่างโครงร่าง EC สำหรับ 12 บ้านใหม่หรือยัง?]`
- **ทรัพยากร Compute:** `[TBD: เครื่อง GPU ฝั่งคณะ ICT / Cloud Credit AWS-GCP ที่พร้อมใช้งานในเดือนที่ 1 คือรุ่นใด?]`
- **โครงสร้างทีมปฏิบัติการ:** `[TBD: รายชื่อ RA / นักศึกษา ป.โท–เอก ที่รับผิดชอบหลักแต่ละสาย: (1) AI/CSI, (2) Hardware/Edge, (3) Dashboard/Alert, (4) Field Trial & Digital Twin]`
- **ความเชื่อมโยงกับงานวิจัยคู่ขนาน (`plan.md`):** `[TBD: หากต้องการต่อยอดจาก 2D 17-keypoint ไปสู่ 3D Mesh (SMPL) + PGGCN ในอนาคต ให้คงโครงสร้าง CSI Preprocessing และ Shared Latent Backbone ให้ใช้ร่วมกับ plan.md ได้]`
