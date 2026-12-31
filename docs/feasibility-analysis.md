# การวิเคราะห์ความเป็นไปได้ของโครงการ (Feasibility Analysis)

> **เอกสารอ้างอิง:** [NRIIS Proposal Forms-79.pdf](./NRIIS%20Proposal%20Forms-79.pdf)  
> **รหัสโครงการ:** 4875437 (ปีงบประมาณ 2570 — แหล่งทุน วช. แผนงาน N13/S2P9)  
> **ชื่อโครงการ:** การพัฒนาโมเดลน้ำหนักเบาสำหรับการเฝ้าระวังผู้สูงอายุด้วยโครงกระดูกจากสัญญาณ Wi-Fi และ Knowledge Distillation เพื่อระบบแจ้งเตือนล่วงหน้าและเร่งด่วน  
> **งบประมาณ / ระยะเวลา:** 550,000 บาท / 1 ปี (12 เดือน)  
> **หน่วยงานหลัก:** คณะเทคโนโลยีสารสนเทศและการสื่อสาร มหาวิทยาลัยมหิดล ร่วมกับ คณะแพทยศาสตร์โรงพยาบาลรามาธิบดี  
> **สถานะในเอกสาร:** แหล่งทุนอนุมัติโครงการ

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

**ภาพรวมความเป็นไปได้: ทำได้บางส่วน (Partially Feasible — ต้องปรับสถาปัตยกรรมและขอบเขตบางส่วนจึงจะส่งมอบได้จริง)**

- **แกนหลักทำได้จริง:** การพัฒนาโมเดลน้ำหนักเบา (3D Conv + CBAM + Knowledge Distillation + INT8/FP16) เพื่อประมาณโครงกระดูก 17 จุดและตรวจจับ 4 กิจกรรมพื้นฐาน/การหกล้ม บน **NVIDIA Jetson Orin Nano Super (67 TOPS)** พร้อม Web Dashboard + LINE Alert สามารถทำได้จริงภายในงบและเวลา
- **จุดเสี่ยงวิกฤต 4 ด้าน:** ข้อเสนอมีข้อขัดแย้งทางฮาร์ดแวร์ (ใช้ Wi-Fi ออนบอร์ดของ Raspberry Pi 5 รับ CSI 3×114 ซึ่งทำไม่ได้จริง), ข้อจำกัดทางฟิสิกส์ของ Wi-Fi ต่อเกณฑ์ 6 พฤติกรรมเสี่ยง (เช่น มุมเอียง 3° และท่านิ่ง 30 นาที), รอยโหว่ทางเทคนิคในสมการ KD/สถิติ/ข้อมูล Open Source และภาระงานที่ล้นกรอบเวลา 12 เดือน (IRB + Field Trial 12 ครัวเรือน + Digital Twin + Q1 + Conference + อนุสิทธิบัตร)

### ตารางประเมินความเป็นไปได้รายองค์ประกอบ

| องค์ประกอบ | เป้าหมายใน Proposal | ระดับความเป็นไปได้ | หมายเหตุสำคัญ |
| :--- | :--- | :---: | :--- |
| **Student Model & Edge Inference** | 3D Conv + CBAM + KD + Pruning/INT8, ขนาดเล็กลง ≥ 50%, Latency ≤ 50 ms/frame | 🟢 **สูง** | ทำได้จริงบน **Jetson Orin Nano Super** (67 TOPS + TensorRT) แต่ไม่ควรฝืนรันบน CPU ของ RPi 5 |
| **Basic Activities & Fall Detection** | ยืน/เดิน/นั่ง/ล้ม, Fall F1 ≥ 90%, Urgent Fall Sensitivity ≥ 95% | 🟢 **สูง** | การล้มมี Doppler signature แรง ทำได้จริงโดยเฉพาะหลังทำ Personal Calibration |
| **XAI Dashboard & Tiered Alert** | 2D/3D Skeleton + XAI + LINE API + Risk Threshold + Usability ≥ 4.0/5 | 🟢 **สูง** | เป็นงาน Software Engineering มาตรฐาน ทำได้ครบตามสเปก |
| **Edge Sensor ด้วย Wi-Fi ออนบอร์ด RPi 5** | ดึง CSI `3 เสา × 114 Subcarriers` ผ่าน Monitor Mode บน RPi 5 โดยไม่ซื้อเซนเซอร์เพิ่ม | 🔴 **เป็นไปไม่ได้ตามสเปก** | Wi-Fi ออนบอร์ดของ RPi 5 เป็น **1×1 SISO (1 เสา)** ไม่ใช่ 3 เสา และคำนวณ AoA ไม่ได้ |
| **6 พฤติกรรมเสี่ยงด้วยเกณฑ์มุมละเอียด** | Accuracy ≥ 80% ทุกท่า (เช่น เอียง 3°, ถือโทรศัพท์แนบหู ≤ 15 ซม. 30 นาที, กุมท้อง 5 นาที) | 🔴 **ต่ำมาก** | ติดข้อจำกัดฟิสิกส์ของคลื่น Wi-Fi และความคลาดเคลื่อนของ Wi-Fi Skeleton (ระดับหลาย ซม.) |
| **Pre-fall ล่วงหน้า ≥ 1.5 วินาที** | Accuracy ≥ 85%, จับได้ก่อนล้ม ≥ 1.5 วินาที | 🟡 **ต่ำ–กลาง** | การล้มเฉียบพลันจริงใช้เวลา ~0.5–1.0 วิ จับล่วงหน้า 1.5 วิ ได้เฉพาะอาการเดินเซต่อเนื่อง |
| **False Alarm ≤ 2 ครั้ง/วัน/ครัวเรือน** | Specificity ≥ 90%, False Alarm ≤ 2 ครั้ง/วัน ตลอด 24 ชม. | 🟡 **กลาง (ต้องออกแบบเพิ่ม)** | ระบบรัน ~1 ล้านเฟรม/วัน ต้องมี Multi-window Confirmation + Cooldown หนักมาก |
| **Digital Twin (Ray Tracing)** | Blender + NVIDIA Sionna (3 บ้าน) ทำ Sensor Placement + Pre-validation + Data Augmentation | 🟡 **กลาง (ทำได้บางส่วน)** | ทำ **Coverage Map / Sensor Placement** ได้ดี แต่สร้าง Synthetic CSI ของ 17-keypoint เพื่อเทรนโมเดลมี Sim-to-Real gap สูง |
| **Field Trial 12 บ้าน + Output ครบใน 12 เดือน** | ต้นแบบ 1 ชุด, 12 บ้าน × 7 วัน, IRB, Policy Brief, อนุสิทธิบัตร 1, Conf 1, Q1 Journal 1 | 🟡 **เสี่ยงสูง (Over-scoped)** | ติดคอขวด IRB (3–6 เดือน) + ต้นแบบ 1 ชุดต้องใช้เวลาเก็บต่อเนื่อง 84 วันเต็ม |

---

## 2. จุดตายหลักที่ต้องแก้ไขก่อนลงมือทำ (Critical Blockers)

### 2.1 ความขัดแย้งด้านฮาร์ดแวร์ Wi-Fi CSI (หน้า 8, 10, 13, 27, 63)

ข้อเสนอระบุว่าจะใช้ **Wi-Fi Chipset บนบอร์ด Raspberry Pi 5 ในโหมด Monitor Mode** เพื่อดึง CSI โดยไม่ซื้อเซนเซอร์ภายนอกเพิ่ม (หน้า 13, 63) แต่ข้อมูลฝึกจาก CBI และ MM-Fi ใช้รูปแบบ **`3 เสาอากาศ × 114 Subcarriers`** (หน้า 8, 10, 49)

**ปัญหาทางวิศวกรรมที่เกิดขึ้น:**
1. **จำนวนเสาอากาศไม่ตรงกัน (1×1 vs 3×3):** ชิป Wi-Fi ออนบอร์ดของ Raspberry Pi 5 (Cypress/Infineon CYW43455) เป็น **1×1 SISO (1 เสาอากาศเดียว)** ไม่มีทางดึงข้อมูล 3 เสาอากาศได้
2. **คำนวณ AoA ไม่ได้:** หน้า 27 ระบุว่าจะทำ Multi-Person Spatial Separation ด้วย **Angle of Arrival (AoA)** ซึ่งทางฟิสิกส์จำเป็นต้องมี Array ของเสาอากาศรับอย่างน้อย 2–3 เสาขึ้นไป (1 เสาไม่สามารถหา phase difference เชิงมุมได้)
3. **ปัญหา Firmware/Driver บน RPi 5:** เครื่องมือดึง CSI ยอดนิยมอย่าง **Nexmon CSI** พัฒนาและเสถียรบน RPi 3B+/4B แต่บน RPi 5 มีการเปลี่ยนแปลง kernel/hardware ทำให้ยังไม่เสถียรสำหรับงาน Production/Field Trial
4. **Hardware Domain Mismatch:** ชิป Broadcom/Cypress ให้จำนวน subcarriers และลักษณะ phase/noise ต่างจากชิป Atheros (TP-Link N750 ใน MM-Fi) หรือ Intel 5300/AX210 ทำให้โมเดลที่เทรนจาก CBI/MM-Fi ไม่สามารถรันตรงๆ บนข้อมูลจาก RPi 5 ได้

---

### 2.2 ขีดจำกัดทางฟิสิกส์ของ Wi-Fi CSI กับ 6 พฤติกรรมเสี่ยง (หน้า 11–12, 36, 68–73)

คลื่น Wi-Fi ย่าน 2.4/5 GHz มีความยาวคลื่น $\lambda \approx 5\text{–}12.5\text{ ซม.}$ และโมเดล Teacher (TED-Net) ได้ค่า `PCK(0.1) = 73.8%` บน MM-Fi หมายความว่าพิกัด 17 จุดที่ทำนายจาก Wi-Fi ยังมี Error เฉลี่ยอยู่ในระดับ **หลายเซนติเมตรถึง ~10–15 ซม.** โดยเฉพาะข้อมือ ข้อศอก และศีรษะ

| พฤติกรรมเสี่ยง | เกณฑ์ใน Proposal (หน้า 68–73) | การประเมินทางฟิสิกส์ |
| :--- | :--- | :--- |
| **1. Pre-fall / Balance Loss** | Torso angle เปลี่ยน ≥ 20° ใน < 0.5 วิ, COM ออกนอกฐาน, จับก่อนล้ม ≥ 1.5 วิ | 🟡 **พอทำได้บางส่วน:** การล้มฉับพลัน (slip/trip) ใช้เวลา ~0.5–1.0 วิ จับล่วงหน้า 1.5 วิ ได้เฉพาะภาวะเดินเซ/ทรงตัวไม่ดีสะสม |
| **2. Abdominal Guarding** | ข้อศอกงอ ≥ 90°, มือใกล้หน้าท้อง, ลำตัวงอ ≥ 15°, นาน ≥ 5 นาที | 🔴 **ยากมาก:** เป็นท่านิ่ง (Static Pose) ไม่มี Doppler change และแยกจากท่ากอดอก/อุ้มหมอน/นั่งดูทีวีได้ยากมาก |
| **3. Antalgic Posture** | **Hip drop ≥ 3°, Shoulder drop ≥ 3°**, Torso tilt ≥ 5°, นาน ≥ 10 นาที | 🔴 **เกินขีดจำกัดฟิสิกส์:** มุมเอียง 3° บนไหล่/สะโพกกว้าง 40 ซม. = ต่างระดับแค่ **~2 ซม.** ซึ่งเล็กกว่า noise ของ Wi-Fi Skeleton (งานอ้างอิง WiProt 2025 ใช้ Wi-Fi + **RGB-D** ไม่ใช่ Wi-Fi ล้วน) |
| **4. Antalgic Gait** | Step length asymmetry ≥ 20%, Stance time asymmetry ≥ 20%, ต่อเนื่อง ≥ 5 ก้าว | 🟢 **เป็นไปได้มากที่สุดในกลุ่ม Pain:** เป็น Dynamic motion ชัดเจน มีจังหวะก้าวและ Doppler ให้จับ (แต่ต้องมีทางเดินโล่ง 3–5 เมตรในแนว Fresnel zone) |
| **5. Hesitation** | เริ่มเคลื่อนไหวช้า > 2 วิ, หยุดชะงัก ≥ 1 วิ, ≥ 3–5 ครั้งใน 5 นาที | 🟢 **เป็นไปได้สูง:** วัดจากความเปลี่ยนแปลงของ Doppler variance / speed envelope ได้โดยไม่ต้องพึ่งพิกัดข้อต่อที่แม่นระดับเซนติเมตร |
| **6. Prolonged Phone Use** | มือห่างหู/ศีรษะ ≤ 15 ซม., ข้อศอก ≥ 90°, ศีรษะเอียง ≤ 15°, นาน 20–30 นาที + Hesitation | 🔴 **ยากมากและไม่สอดคล้องพฤติกรรมจริง:** ท่านิ่ง 30 นาทีแยกจากท่านั่งเท้าคาง/พักผ่อนไม่ได้ และผู้สูงอายุจำนวนมากคุยโทรศัพท์แบบ **เปิดลำโพง (Speakerphone)** หรือวิดีโอคอลมากกว่าถือแนบหู 30 นาที |

---

### 2.3 รอยโหว่ทางเทคนิคและสถิติในโครงสร้าง AI (หน้า 14, 39, 49, 51–62)

1. **Soft Label Distillation (KL-Div) ไม่สอดคล้องกับ Output ของ TED-Net (หน้า 24, 36, 52–57):**
   - เอกสารอธิบาย Soft Label Distillation ด้วยสมการ `Softmax + KL-Divergence` สำหรับงาน Classification (ยกตัวอย่าง 4 คลาส ยืน/เดิน/นั่ง/ล้ม และตัวอย่างความรุนแรงโรค 3 คลาส)
   - แต่ **TED-Net เป็นโมเดล 2D Keypoint Pose Estimation** (เอาต์พุตคือพิกัด $(x, y)$ 17 จุด ไม่ใช่ class logits)
   - *แนวทางที่ถูกต้อง:* ต้องกำหนดให้ชัดว่าส่วน Pose Estimation ใช้ **Coordinate L1/MSE Loss + 2D Gaussian Heatmap KL/MSE Loss** และแยก Soft Label KD (KL-Div) ไปใช้เฉพาะส่วน **Action/Behavior Classifier Head**
2. **ความขัดแย้งระหว่าง Raspberry Pi กับ Jetson Orin Nano ทั้งเล่ม:**
   - หน้า 7, 11, 25, 28, 31, 40, 47–48, 59–60, 63 ระบุว่า Student Model รันบน **Raspberry Pi** ด้วย Latency ≤ 50 ms/frame
   - หน้า 13, 39, 61, 63–64 ระบุว่า **ไม่ประมวลผลโมเดลบน Pi** แต่ให้ Pi ส่ง CSI ผ่าน LAN ไปรันบน **NVIDIA Jetson Orin Nano Super 8GB (67 TOPS)**
3. **Format ไม่ตรงกันของชุดข้อมูล Open Source (หน้า 14, 49):**
   - **MM-Fi:** ชิป Atheros (`3×114` subcarriers), มี 17-keypoint skeleton GT, 40 คน, 27 กิจกรรม (คนวัยหนุ่มสาวในห้องแล็บ — ไม่มีท่า 6 พฤติกรรมเสี่ยงผู้สูงอายุ)
   - **WiMANS:** ชิป Intel 5300 (**`3×30` subcarriers**), เน้น multi-user activity — **ไม่มี 17-keypoint skeleton GT** และ tensor shape ไม่ตรงกับ `3×114` ไม่สามารถนำมาเทรนรวมกันตรงๆ ได้โดยไม่ทำ subcarrier alignment / pre-training แยก task
4. **ความย้อนแย้งในเงื่อนไขการเทรน Student กับเป้า PCK ≥ 75% (หน้า 52, 59):**
   - หน้า 52 ระบุให้ Student เรียนจาก Soft Labels/Attention ของ Teacher *เท่านั้น* ไม่เรียนจากข้อมูล CBI โดยตรง — แต่ในทางปฏิบัติหากไม่ใส่ Ground Truth Hard Label Loss คุมด้วย Student จะมีเพดานความแม่นยำต่ำกว่า Teacher (`73.8%`) ทำให้ยากที่จะถึงเป้า `PCK(0.1) ≥ 75%`
5. **ปัญหา Data Leakage และวิธีทดสอบสถิติ (หน้า 39, 48–49, 62):**
   - หน้า 49 แบ่ง CBI 13 คนแบบ Random Stratified Split (70/15/15) ซึ่งอาจทำให้ข้อมูลของบุคคลเดียวกันปนอยู่ทั้ง Train และ Test → ควรเปลี่ยนเป็น **Cross-Subject Split (Leave-Subjects-Out)**
   - หน้า 39, 48, 62 ใช้ **Paired t-test โดยหวังให้ $p \ge 0.05$** เพื่อสรุปว่า Student เทียบเท่า Teacher — ในทางสถิติ (โดยเฉพาะกลุ่มตัวอย่างเล็ก $N=12$) การได้ $p \ge 0.05$ ไม่ได้พิสูจน์ว่าเท่ากัน (อาจเกิดจาก statistical power ต่ำ) ควรใช้ **Non-inferiority Test / TOST (Two One-Sided Tests)** แทนเพื่อให้ผ่านมาตรฐานวารสาร Q1

---

### 2.4 คอขวดด้านข้อมูล CBI, จริยธรรม (IRB), เวลา และงบประมาณ (12 เดือน / 550,000 บาท)

1. **ความพร้อมของข้อมูล CBI (13 ครัวเรือน):** ข้อเสนอระบุว่า CBI ยัง "อยู่ระหว่างดำเนินการ" (หน้า 6–7) ต้องตรวจสอบก่อนว่าข้อมูล 13 บ้านเสร็จสมบูรณ์แล้วหรือไม่ และมีเหตุการณ์จริงของ **6 พฤติกรรมเสี่ยง** (เช่น ล้มจริง, กุมท้อง, เดินกะเผลก, คุยโทรศัพท์ 30 นาที) เพียงพอต่อการฝึกโมเดลหรือไม่
2. **คอขวด IRB/EC:** การติดตั้ง **กล้อง RGB** ในบ้านพักอาศัยผู้สูงอายุใหม่ 12 ครัวเรือนเพื่อเก็บ Ground Truth (หน้า 13, 63) เป็นข้อมูลส่วนบุคคลอ่อนไหวสูง (PDPA/GDPR Special Category) ขั้นตอนขออนุมัติ EC/IRB มักใช้เวลา **3–6 เดือน**
3. **คอขวดฮาร์ดแวร์ Field Trial:** หน้า 13 ระบุสร้างต้นแบบ **1 ชุด** แต่ต้องเก็บข้อมูลและทำ Personal Calibration **12 ครัวเรือน × 7 วัน = 84 วันเต็ม** (เกือบ 3 เดือนต่อเนื่องโดยห้ามเครื่องเสียและไม่นับเวลาติดตั้ง/ขนย้าย)
4. **งบประมาณและภาระ Output ตึงมาก:** ในงบ 550,000 บาท และเวลา 12 เดือน ต้องส่งมอบครบทั้ง Prototype + Field Trial 12 บ้าน + Digital Twin 3 บ้าน + XAI Dashboard + คู่มือ 2 เล่ม + Usability Test แพทย์ 5–10 คน + Policy Brief + **อนุสิทธิบัตร 1 ฉบับ** + **International Conference 1** + **Q1 Journal 1** (ทั้งนี้ค่า APC วารสาร Q1 Open Access เพียงอย่างเดียวอาจสูงถึง 60,000–120,000 บาท หากไม่ได้เลือก Subscription model)

---

## 3. ส่วนที่แข็งแรงและทำได้จริง (High-Feasibility Core)

- **ความร่วมมือทางคลินิก (ICT Mahidol + รพ.รามาธิบดี):** มีแพทย์และพยาบาลร่วมกำหนดโจทย์และช่วยทำ Usability Evaluation ทำให้ได้เปรียบด้าน Clinical Relevance และโอกาสตีพิมพ์ในวารสาร Q1 สาย Health Informatics / Biomedical Engineering
- **แนวคิด Two-Stage (Group Model + 7-Day Personal Calibration):** เป็นแนวทางที่ถูกต้องทางวิศวกรรมสำหรับแก้ปัญหา Domain Shift ของ Wi-Fi CSI ข้ามบ้านและข้ามบุคคล (Cross-Environment / Cross-Subject)
- **Jetson Orin Nano Super (67 TOPS):** มีกำลังประมวลผลสูงเกินพอสำหรับรัน Student Model (3D Conv + CBAM) ที่แปลงเป็น TensorRT FP16/INT8 ให้ได้ Latency ต่ำกว่า 50 ms/frame แบบสบายๆ
- **ระบบแจ้งเตือน 3 ระดับ + XAI Dashboard:** ออกแบบตอบโจทย์ผู้ใช้งานจริง และลดปัญหา Alert Fatigue ได้ดีหากวางกลไก Multi-layer Filtering อย่างเหมาะสม

---

## 4. แผนลดความเสี่ยงเพื่อให้ทำสำเร็จจริง (Actionable De-risking Plan)

หากต้องดำเนินการโครงการนี้ให้ผ่าน KPI และส่งมอบงานได้ครบใน 12 เดือน แนะนำให้ปรับ 6 ประเด็นหลักดังนี้:

### 1) ล็อกฮาร์ดแวร์รับ CSI ให้ตรงกับ CBI ตั้งแต่เดือนที่ 1
- **ยกเลิกการใช้ Wi-Fi ออนบอร์ดของ Raspberry Pi 5** ในการดึง CSI
- เปลี่ยนมาใช้ชุดรับ CSI แบบ **3 เสาอากาศ** รุ่นเดียวกับโครงการ CBI (เช่น Router Atheros 3×3 / Mini-PC + Intel 5300 หรือ AX210 + PicoScenes หรือ Asus RT-AC86U + Nexmon 3×3) เพื่อให้ Tensor shape (`3×114`) ตรงกับข้อมูลฝึกและรองรับ AoA ได้จริง
- จัดเตรียมชุดเก็บข้อมูลภาคสนาม **อย่างน้อย 2–3 ชุด** เพื่อเก็บข้อมูล 12 ครัวเรือนแบบคู่ขนาน ลดเวลาจาก 84 วันเหลือ ~30–40 วัน

### 2) ยึดสถาปัตยกรรม Jetson Orin Nano Super เป็นตัวรันโมเดลหลัก
- กำหนดให้ชัดเจนในเอกสารเทคนิคและรายงานว่า **Inference รันบน Jetson Orin Nano Super (TensorRT FP16/INT8)** เพื่อผ่านเกณฑ์ Latency ≤ 50 ms/frame อย่างเสถียร ส่วน Sensor Node ทำหน้าที่ดึง/สตรีม CSI เท่านั้น

### 3) ปรับสถาปัตยกรรม AI เป็นแบบ Hybrid Dual-Path (เชื่อมโยงกับ [plan.md](../plan.md))
- **Pose Branch:** ใช้ Student Model (3D Conv + CBAM) เทรนด้วย **Hard Keypoint Loss (L1/Smooth-L1) + Heatmap/Feature/Attention KD** จาก TED-Net (ไม่ทิ้ง Hard Label Loss)
- **Risk Behavior Branch:** อย่าวัดมุมละเอียด 3° จาก 2D Skeleton อย่างเดียว ให้ใช้ **Dual-Path Fusion** ผสาน Feature โดยตรงจาก CSI (Doppler, Velocity, Variance, Inactivity duration) เข้ากับ Skeleton features (แนวเดียวกับ `Direct CSI Path + Skeleton Path` ใน [plan.md](../plan.md))
- **จัดกลุ่มความคาดหวังของ 6 พฤติกรรมเสี่ยง:**
  - *กลุ่ม Dynamic (ทำได้แม่นยำสูง):* Fall, Pre-fall (instability/staggering), Antalgic Gait, Hesitation
  - *กลุ่ม Static/Contextual (ต้องใช้ Temporal & Zone Logic เสริม):* Abdominal Guarding, Antalgic Posture, Prolonged Phone Use (เน้นจับรูปแบบการหยุดนิ่งผิดปกติ/micro-motion ร่วมกับเวลาต่อเนื่อง และออกแบบการทดสอบแบบ semi-scripted protocol ร่วมกับแพทย์ในการประเมินคลินิก)
- **คุม False Alarm ≤ 2 ครั้ง/วัน:** ใช้ Sliding Window Confirmation (ต้องตรวจพบต่อเนื่องตามกรอบเวลา) + Cooldown + State-Machine Transition check

### 4) ลดขอบเขต Digital Twin ให้คุ้มค่าเวลา
- ใช้ Blender + NVIDIA Sionna สำหรับ **Optimal Sensor Placement (Coverage Map)** และใช้เป็น **Visual Sandbox สื่อสารกับแพทย์** ใน 3 บ้านนำร่องเท่านั้น
- หลีกเลี่ยงการทุ่มเวลาพัฒนา Synthetic Dynamic Human CSI 17-keypoint เพื่อนำมาเทรนโมเดล (เพราะ Sim-to-Real gap สูงและเกินกรอบ 12 เดือน)

### 5) ปรับมาตรฐานการทดลองและสถิติให้พร้อมส่ง Q1 Journal
- ใช้ **Cross-Subject Split** (ไม่ปนคนเดียวกันระหว่าง Train/Test)
- ใช้ **Non-inferiority Test (TOST)** แทน Paired t-test ($p \ge 0.05$) เพื่อพิสูจน์ว่า Student Model มีประสิทธิภาพไม่ด้อยกว่า Teacher อย่างถูกต้องตามหลักสถิติ
- แยกการเทรนบน MM-Fi (3×114, มี Skeleton GT) ออกจากการใช้ WiMANS (3×30, ไม่มี Skeleton GT — ใช้ได้เฉพาะ Pre-training หรือ Multi-person presence/activity)
- เลือกส่งวารสาร Q1 แบบ **Non-OA / Subscription (ฟรีค่าตีพิมพ์)** เช่น *IEEE Internet of Things Journal*, *IEEE Sensors Journal*, *IEEE Journal of Biomedical and Health Informatics* เพื่อประหยัดงบ 550,000 บาท

### 6) Checklist เร่งด่วนเดือนที่ 1 (Go / No-Go Verification)
- [ ] **ตรวจสอบชุดข้อมูล CBI (13 ครัวเรือน):** ยืนยันว่าไฟล์ดิบมีอยู่ครบ, format CSI คือ `3×114` จริง, มีเวลา sync กับ 17 keypoints ชัดเจน และเช็กจำนวนตัวอย่างจริงของทั้ง 6 พฤติกรรมเสี่ยง
- [ ] **ยื่นขอจริยธรรมการวิจัยในมนุษย์ (IRB/EC):** ยื่นทันทีในเดือนที่ 1 สำหรับการเก็บข้อมูล Field Trial 12 ครัวเรือน (รวมการบันทึกกล้อง RGB ช่วง 7 วันแรก)
- [ ] **ทดสอบ Pipeline รับ CSI จริงในห้องแล็บ:** ยืนยันฮาร์ดแวร์ตัวรับ CSI 3 เสา + การสตรีมเข้า Jetson Orin Nano Super ก่อนสั่งซื้ออุปกรณ์ทั้งหมด
- [ ] **ล็อกกำลังคน:** ระบุผู้รับผิดชอบหลักระดับปฏิบัติการ (RA / นักศึกษา ป.โท–เอก) แยกชัดระหว่างสาย AI/CSI, สาย Edge/Hardware และสาย Dashboard/Field Trial
