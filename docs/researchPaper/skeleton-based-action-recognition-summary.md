# สรุปงานวิจัย: Prototype-guided Graph Construction and Group Attention Refinement for Skeleton-based Action Recognition (PGGCN)

> **ข้อมูลเอกสารต้นฉบับ**
> - **ชื่อเรื่อง:** *Prototype-guided graph construction and group attention refinement for skeleton-based action recognition*
> - **ผู้แต่ง:** Zhentao Hu, Junjie Liu, Xiaolong Wang, Ning Zhou, Wenkui Zheng (Henan University & Xinxiang University, China)
> - **วารสาร:** *Image and Vision Computing*, Vol. 178 (2027), 106303 (Elsevier)
> - **DOI:** [10.1016/j.imavis.2026.106303](https://doi.org/10.1016/j.imavis.2026.106303)
> - **ไฟล์ต้นฉบับ:** [skeleton-based action recognition.pdf](./skeleton-based%20action%20recognition.pdf)

---

## 1. ภาพรวมและสรุปใจความสำคัญ (Executive Summary)

งานวิจัยนี้นำเสนอสถาปัตยกรรมโครงข่ายประสาทเทียมแบบกราฟชื่อ **PGGCN** (*Prototype-guided Graph Construction and Group Attention Refinement Network*) สำหรับการรู้จำท่าทางมนุษย์จากข้อมูลโครงกระดูก 3 มิติ (3D Skeleton-based Action Recognition) โดยต่อยอดจากฐานของ **BlockGCN** เพื่อแก้ 2 คอขวดหลักของ Adaptive GCN ในปัจจุบัน:

1. **ช่องว่างทางความหมายในการสร้างกราฟ (Semantic Gap in Dynamic Topology):** วิธีสร้างกราฟแบบปรับตัวได้เดิมมักพึ่งพาความคล้ายคลึงของ feature ระดับต่ำ (low-level self-similarity) หรือการ optimize แบบปิดทึบ (black box) ทำให้โครงสร้างกราฟไม่ได้รับการชี้นำจากความหมายระดับสูงของท่าทาง (เช่น ท่า "เตะ" กับท่า "โบกมือ" ควรมีโครงสร้างความสัมพันธ์ระหว่างข้อต่อต่างกันชัดเจน)
2. **การละเลยความสัมพันธ์ร่วมระหว่างกลุ่ม Channel (Underexplored Channel Synergy):** หลังผ่าน GCN spatial aggregation แล้ว feature tensor มักมีความซ้ำซ้อน (redundancy) แต่โมเดลส่วนใหญ่ยังขาดกลไกในการเชื่อมโยงการทำงานร่วมกันแบบไดนามิกระหว่างกลุ่มของ feature ในมิติ channel

### 2 นวัตกรรมหลักของ PGGCN

```mermaid
flowchart LR
    P1["ปัญหาที่ 1: Semantic Gap<br/>กราฟไดนามิกขาดการชี้นำจาก<br/>ความหมายระดับสูงของท่าทาง"] --> S1["PGC + IPSN<br/>ใช้ Learnable Class Prototypes<br/>ผสม Basis Graphs + Sinkhorn & Top-p"]
    P2["ปัญหาที่ 2: Channel Redundancy<br/>ขาดการเชื่อมโยงการทำงานร่วมกัน<br/>ระหว่างกลุ่ม Feature ในมิติ Channel"] --> S2["GAR Module<br/>แบ่ง Channel เป็น G กลุ่ม<br/>ใช้ MHSA แลกเปลี่ยนข้อมูล + Recalibrate"]
    S1 --> M["PGGCN Architecture<br/>10-Stage (PGGC → GAR → MS-TC)<br/>1.8M Params | 1.8G FLOPs"]
    S2 --> M
    M --> R["ผลลัพธ์ SOTA ที่กะทัดรัด<br/>NTU-60: 93.1% / 96.8%<br/>NTU-120: 90.3% / 91.4%<br/>NW-UCLA: 97.0%"]
```

---

## 2. พื้นฐานทางคณิตศาสตร์และ Topology Encoding ที่นำมาใช้ร่วมกัน

### 2.1 ข้อมูลนำเข้าและการคำนวณ GCN พื้นฐาน

โมเดลรับข้อมูลเป็นลำดับพิกัดข้อต่อโครงกระดูก (pre-extracted skeleton coordinates ไม่ใช่วิดีโอ RGB) ขนาด mini-batch $\mathbf{X}^{(0)} \in \mathbb{R}^{B \times C_{in} \times T \times N \times M}$ โดย:
- $B$: ขนาด batch
- $C_{in} = 3$: มิติพิกัดข้อต่อ $(x, y, z)$
- $T = 64$: จำนวนเฟรมเวลา (resize ให้คงที่)
- $N$: จำนวนข้อต่อร่างกาย (เช่น 25 ข้อต่อใน NTU RGB+D)
- $M$: จำนวนบุคคลสูงสุดในฉาก (รวมเข้ากับมิติ $B$ ระหว่างสกัด feature)

สำหรับหนึ่งเฟรมที่มี feature matrix $X \in \mathbb{R}^{N \times C}$ และ adjacency matrix $A \in \{0, 1\}^{N \times N}$ การแพร่กระจายข้อมูลของ GCN มาตรฐานคือ:

$$Z = \sigma(\tilde{A} X W)$$

โดย $\hat{A} = A + I_N$ (เพิ่ม self-loop), $\hat{D}_{ii} = \sum_j \hat{A}_{ij}$ คือ degree matrix, $\tilde{A} = \hat{D}^{-\frac{1}{2}} \hat{A} \hat{D}^{-\frac{1}{2}}$ คือ symmetrically normalized adjacency matrix, $W \in \mathbb{R}^{C \times C'}$ คือเมทริกซ์น้ำหนักที่เรียนรู้ได้ และ $\sigma(\cdot)$ คือ activation function

### 2.2 การเข้ารหัสโครงสร้างกราฟแบบคงที่และแบบไดนามิก (จาก BlockGCN)

เพื่อป้องกันปัญหา **Catastrophic Forgetting** ของโครงสร้างกายภาพโครงกระดูกระหว่างการเทรน PGGCN นำกลไก topology encoding 2 แบบจาก BlockGCN มาผสานร่วมกับ PGC:

1. **Static Topology Encoding (สาขา Static Prior):**
   - คำนวณระยะทางสั้นที่สุดบนกราฟกายภาพ (**Shortest Path Distance: SPD**) ระหว่างข้อต่อ $v_i$ และ $v_j$ เป็นค่าจำนวนเต็ม $d_{ij}$
   - นำ $d_{ij}$ ไปดึงค่าจากตาราง embedding ที่เรียนรู้ได้ (**Look up**):
     $$\mathbf{B}_{ij} = \mathbf{E}_{static}(d_{ij}), \quad \mathbf{B} \in \mathbb{R}^{N \times N}$$
   - เนื่องจากความสัมพันธ์ระยะทาง $d_{ij}$ ไม่เปลี่ยนแปลง ตาราง $\mathbf{B}$ จึงช่วยรักษาโครงสร้างกายภาพของร่างกายมนุษย์ไว้อย่างถาวร

2. **Dynamic Topology Encoding (สาขา Topology Feature):**
   - ใช้เครื่องมือทาง computational topology คือ **Persistent Homology** (กราฟถ่วงน้ำหนักจากระยะ Euclidean $w_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|_2$, Graph Filtration ตามเกณฑ์ $\varepsilon_1, \varepsilon_2, \varepsilon_3$ และ Vietoris–Rips complex โดย $H_0$ ติดตาม connected components) เพื่อสกัด persistence barcodes $\mathcal{D}$
   - แปลง barcodes เป็น feature ที่หาอนุพันธ์ได้แล้วฉายเข้าสู่ปริภูมิของ GCN:
     $$\mathbf{C} = f_\theta(\Psi(\mathcal{D}))$$
   - นำ $\mathbf{C}$ ไปบวกเสริมกับ feature ขาเข้าก่อนทำ spatial aggregation

---

## 3. ระเบียบวิธีที่นำเสนอ (Proposed Methodology)

### 3.1 โมดูลที่ 1: Prototype-guided Dynamic Graph Constructor (PGC)

![PGC Pipeline](images/pggcn/fig1_pgc_pipeline.png)
*รูปที่ 1 (Fig. 1): โครงสร้างการทำงานของโมดูล PGC และรายละเอียดภายใน IPSN (กรอบประด้านล่าง) แสดงการเชื่อมโยง feature ของอินพุตกับ learnable prototypes เพื่อผสม basis graphs และปรับสมดุลด้วย Sinkhorn + Top-p mask*

PGC ถูกออกแบบเพื่อสร้างกราฟความสัมพันธ์เชิงความหมายระดับโลก (global, class-related topology) ที่ปรับเปลี่ยนตามอินพุตแต่ละตัวอย่าง โดยมีพารามิเตอร์ที่เรียนรู้ได้ 2 ชุด (สุ่มค่าเริ่มต้นจาก $\mathcal{N}(0, 1)$ และปรับด้วย backpropagation ร่วมกับทั้งเครือข่าย):
- **Class Prototypes:** $\mathbf{P} \in \mathbb{R}^{K \times C'}$ (ตัวแทนคุณลักษณะหลักของแต่ละท่าทาง)
- **Basis Graphs:** $\mathbf{A}_{basis} \in \mathbb{R}^{K \times N \times N}$ (กราฟฐานประจำแต่ละคลาส)

โดย $K$ คือจำนวนคลาสของท่าทางทั้งหมดในชุดข้อมูล

#### ขั้นตอนการสร้าง Dynamic Graph ($\mathbf{A}_{dynamic}$)
1. **สกัดคุณลักษณะรวมของลำดับท่าทาง (GAP):** จาก feature หลังแปลง $\mathbf{X}' \in \mathbb{R}^{T \times N \times C'}$
   $$\mathbf{x}_{global} = \text{GAP}(\mathbf{X}') \in \mathbb{R}^{C'}$$
2. **วัดความคล้ายคลึงเชิงโคไซน์กับทุก Prototype:**
   $$s_k = \frac{\mathbf{x}_{global}^\top \mathbf{p}_k}{\|\mathbf{x}_{global}\|_2 \|\mathbf{p}_k\|_2}, \quad k = 1, \dots, K$$
3. **แปลงเป็นค่าน้ำหนักความสนใจด้วย Softmax:**
   $$\mathbf{w} = \text{softmax}(\mathbf{s}) \in \mathbb{R}^K$$
4. **รวม Basis Graphs แบบถ่วงน้ำหนัก:**
   $$\mathbf{A}_{dynamic} = \sum_{k=1}^{K} w_k \cdot \mathbf{A}_k, \quad \mathbf{A}_k \in \mathbf{A}_{basis}$$

#### ขั้นตอน Info-Preserving Sinkhorn Normalization (IPSN)
เนื่องจาก $\mathbf{A}_{dynamic}$ อาจมีค่าติดลบและอาจกระจายน้ำหนักไม่สมดุล IPSN จึงทำงานเป็น 2 สาขาขนานกันแล้วนำมาผสาน:

1. **แปลงเป็นค่าบวกทั้งหมด:** $\mathbf{A}_+ = \exp(\mathbf{A}_{dynamic})$
2. **สาขา Global Normalization (Sinkhorn–Knopp):** ทำการ normalize ผลรวมของแถวและหลักให้เท่ากับ 1 สลับกัน $T_s$ รอบ เพื่อให้ได้เมทริกซ์กึ่ง doubly stochastic $\mathbf{A}_{norm} = \mathbf{A}_{T_s}$:
   $$\mathbf{A}'_t = \text{RowNorm}(\mathbf{A}_{t-1}), \quad \mathbf{A}_t = \text{ColNorm}(\mathbf{A}'_t), \quad t = 1, \dots, T_s$$
3. **สาขา Sparse High-weight Preservation (Top-$p$):** คัดเลือกเฉพาะการเชื่อมต่อที่แข็งแรงที่สุดในสัดส่วน $p = 30\%$ เพื่อป้องกันไม่ให้ Sinkhorn เกลี่ยขอบสำคัญจนจางเกินไป:
   $$\tau = \text{TopK}(\text{Flatten}(\mathbf{A}_+), p = 30\%)$$
   $$\mathbf{M}_{imp}(i, j) = \begin{cases} 1, & \text{if } \mathbf{A}_+(i, j) \ge \tau \\ 0, & \text{otherwise} \end{cases}$$
   $$\mathbf{A}_{imp} = \frac{\mathbf{A}_+ \odot \mathbf{M}_{imp}}{\|\mathbf{A}_+ \odot \mathbf{M}_{imp}\|_1}$$
4. **ผสานทั้งสองสาขาด้วยค่าน้ำหนัก $\lambda \in [0, 1]$ (ใช้ $\lambda = 0.1$):**
   $$\mathbf{A}_{final} = (1 - \lambda) \cdot \mathbf{A}_{norm} + \lambda \cdot \mathbf{A}_{imp}$$

#### ตัวอย่างผลลัพธ์ระหว่างทางจริงของ PGC (Actual Intermediate Outputs)

![Actual PGC Intermediate Representations](images/pggcn/fig4_pgc_intermediate.png)
*รูปที่ 2 (Fig. 4): ค่าจริงที่สกัดจากโมเดล PGGCN ที่เทรนแล้วบน NTU RGB+D 120 X-Sub (bone stream, sample `test_0`, person 1)*

- **(a) Cosine similarities:** ค่าความคล้ายคลึงของตัวอย่างกับ prototype ทั้ง 120 ตัว (แท่งสีส้มคือ 3 อันดับสูงสุด)
- **(b) Top-3 Basis Graphs & Weights:** ตัวอย่างกราฟฐานที่มีน้ำหนักสูงสุด 3 อันดับ (Basis #12, #106, #38) โดยทั้ง 120 กราฟฐานถูกรวมแบบถ่วงน้ำหนักเพื่อสร้าง (c)
- **(c) Raw Dynamic Graph ($\mathbf{A}_{dynamic}$):** กราฟดิบที่ยังมีทั้งค่าบวกและลบ (ช่วงประมาณ $-3\times 10^{-3}$ ถึง $+3\times 10^{-3}$)
- **(d) Binary Importance Mask ($\mathbf{M}_{imp}$):** หน้ากากเลือกเฉพาะการเชื่อมต่อ Top 30% ที่โดดเด่นที่สุด
- **(e) Final PGC Graph ($\mathbf{A}_{final}$):** กราฟสุทธิหลัง IPSN ที่รักษาทั้งเสถียรภาพเชิงโครงสร้าง (จาก Sinkhorn) และจุดเชื่อมโยงสำคัญเฉพาะท่าทาง (จาก Top-$p$ mask)

#### ความแตกต่างของ PGC เทียบกับงาน Prototype อื่นในสาขาเดียวกัน

| วิธี | วิธีสร้าง Prototype | วิธีนำไปใช้งาน | ใช้ตอน Inference หรือไม่ |
| :--- | :--- | :--- | :---: |
| **Part-aware Prototypical Graph Net [30]** | สกัดจาก support samples (body & part level) | จับคู่ query–support สำหรับ one-shot classification | ใช้จับคู่ระยะ |
| **FR-Head [31]** | อัปเดตแบบ EMA จากตัวอย่างที่ทำนายมั่นใจ | ใช้ใน auxiliary contrastive loss ปรับปรุง feature | **ถอดออกได้** |
| **ProtoGCN [32]** | Learnable memory vectors | ใช้ joint-pair topology ดึง memory มา reconstruct relation features | ใช้ |
| **PGC (งานนี้)** | Learnable class prototypes + learnable basis graphs | ใช้ cosine affinity ของ global feature ผสม adjacency basis graphs โดยตรง | **ใช้สร้างกราฟโดยตรง** |

---

### 3.2 โมดูลที่ 2: Group Attention Refinement (GAR)

![GAR Pipeline](images/pggcn/fig2_gar_pipeline.png)
*รูปที่ 3 (Fig. 2): โครงสร้างของโมดูล GAR แสดงการแบ่ง channel เป็น $G$ กลุ่ม การหาตัวแทนกลุ่ม (GAP + Stack) การแลกเปลี่ยนข้อมูลข้ามกลุ่มด้วย MHSA และการปรับน้ำหนัก channel (MLP + Sigmoid)*

หลังจาก GCN รวมข้อมูลเชิงพื้นที่ได้ $\mathbf{H}_{gcn} \in \mathbb{R}^{B \times C \times T \times N}$ โมดูล GAR จะปรับแต่ง feature ในมิติ channel 4 ขั้นตอนดังนี้:

1. **Channel Split:** แบ่ง channel ออกเป็น $G$ กลุ่ม (latent channel subspaces โดยไม่ต้องใช้ label แบ่งส่วนร่างกาย) ได้ $\mathbf{H}_g \in \mathbb{R}^{B \times C_G \times T \times N}$ โดย $C_G = C / G$ (ในการทดลองใช้ $G = 8$)
2. **Group Descriptor Pooling (GAP) & Stack:** หาค่าเฉลี่ยตามแกนเวลา $T$ และข้อต่อ $N$ สำหรับแต่ละกลุ่ม $g$ และตัวอย่าง $b$:
   $$\mathbf{h}_g^{(b)} = \frac{1}{T \cdot N} \sum_{t=1}^{T} \sum_{i=1}^{N} \mathbf{H}_g^{(b, :, t, i)} \in \mathbb{R}^{C_G}$$
   แล้วเรียงกลุ่มทั้ง $G$ กลุ่มเข้าด้วยกันเป็นลำดับ $\mathbf{S}^{(b)} = [\mathbf{h}_1^{(b)}; \dots; \mathbf{h}_G^{(b)}] \in \mathbb{R}^{G \times C_G}$
3. **Inter-Group Multi-Head Self-Attention (MHSA):** แลกเปลี่ยนข้อมูลระหว่างกลุ่มผ่าน $R$ attention heads (ใช้ $R = 4$, ได้มิติต่อ head $d = C_G / R$ คือ 4 หรือ 8 และ attention matrix ขนาดเล็กเพียง $8 \times 8$ ต่อ head):
   $$\mathbf{A}_r^{(b)} = \text{softmax}\!\left(\frac{(\mathbf{S}^{(b)}\mathbf{W}_r^Q)(\mathbf{S}^{(b)}\mathbf{W}_r^K)^\top}{\sqrt{d}}\right), \quad \mathbf{Z}_r^{(b)} = \mathbf{A}_r^{(b)}\mathbf{S}^{(b)}\mathbf{W}_r^V$$
   โดยค่า $A_{r,ij}^{(b)}$ แสดงการมีส่วนร่วมแบบมีทิศทางจากกลุ่มต้นทาง $j$ ไปยังกลุ่มปลายทาง $i$ จากนั้นนำผลทุก head มาต่อกันและฉายเชิงเส้นได้กลุ่มที่ปรับแต่งแล้ว $[\mathbf{h}'_1, \dots, \mathbf{h}'_G]$
4. **Channel-wise Recalibration:** รวมกลุ่มกลับเป็น $\mathbf{h}'_{cat} \in \mathbb{R}^{B \times C \times 1 \times 1}$ แล้วผ่าน MLP (ใช้ $1 \times 1$ Conv สองชั้นคั่นด้วย ReLU และปิดท้ายด้วย Sigmoid) เพื่อสร้างค่าน้ำหนักในช่วง $(0, 1)$ แล้วคูณกลับเข้า feature เดิม:
   $$\mathbf{w}_{channel} = \sigma\!\left(\text{Conv}_{1\times 1}(\text{ReLU}(\text{Conv}_{1\times 1}(\mathbf{h}'_{cat})))\right) \in \mathbb{R}^{B \times C \times 1 \times 1}$$
   $$\mathbf{H}_{refined} = \mathbf{H}_{gcn} \odot \mathbf{w}_{channel}$$

> **จุดเด่นของ GAR:** แตกต่างจาก channel attention ทั่วไป (เช่น SE-Net) หรือ channel-wise topology (เช่น CTR-GCN) เพราะ GAR สร้างเมทริกซ์ปฏิสัมพันธ์ $G \times G$ แบบครบคู่ระหว่างกลุ่ม feature หลัง spatial aggregation ทำให้แต่ละกลุ่มสามารถดึงหลักฐานเสริมจากกลุ่มอื่นมาช่วยแยกแยะท่าทางที่คล้ายกันได้

---

### 3.3 สถาปัตยกรรมภาพรวมของ PGGCN (Overall Architecture)

![PGGCN Architecture](images/pggcn/fig3_pggcn_architecture.png)
*รูปที่ 4 (Fig. 3): (a) หน่วย PGGC ที่รวม Semantic graph (PGC) + Static prior + Topology feature และ (b) โครงข่าย PGGCN เต็มรูปแบบจำนวน 10 บล็อก*

#### โครงสร้างการไหลของข้อมูลและขนาด Tensor ตลอดเครือข่าย

```mermaid
flowchart TD
    In["Input Skeleton Sequence<br/>B × 3 × 64 × N"] --> Emb["Joint Embedding<br/>B × 128 × 64 × N"]
    Emb --> B1["Blocks 1–4 (×4)<br/>PGGC → GAR → MS-TC (+Res)<br/>128 → 128, stride s_t = 1<br/>Output: B × 128 × 64 × N"]
    B1 --> B5["Block 5<br/>PGGC → GAR → MS-TC (+Res)<br/>128 → 256, stride s_t = 2<br/>Output: B × 256 × 32 × N"]
    B5 --> B6["Blocks 6–7 (×2)<br/>PGGC → GAR → MS-TC (+Res)<br/>256 → 256, stride s_t = 1<br/>Output: B × 256 × 32 × N"]
    B6 --> B8["Block 8<br/>PGGC → GAR → MS-TC (+Res)<br/>256 → 256, stride s_t = 2<br/>Output: B × 256 × 16 × N"]
    B8 --> B9["Blocks 9–10 (×2)<br/>PGGC → GAR → MS-TC (+Res)<br/>256 → 256, stride s_t = 1<br/>Output: B × 256 × 16 × N"]
    B9 --> Head["Global Average Pooling (GAP)<br/>→ Linear (FC) → Softmax<br/>Output: Action Probabilities (K classes)"]
```

- **หน่วย PGGC (Fig. 3a):** นำกราฟเชิงความหมายจาก PGC มาบวกกับ Static Prior ($\mathbf{B}$) เพื่อใช้ทำ graph convolution บน feature ที่เสริมด้วย Dynamic Topology Feature ($\mathbf{C}$) แล้วผ่าน Weight Matrix, Batch Normalization, Residual connection และ ReLU
- **MS-TC (Multi-Scale Temporal Convolution):** ใช้โครงสร้างตาม CTR-GCN เพื่อจับความสัมพันธ์เชิงเวลาหลายสเกล
- **4-Stream Fusion:** ตอนประเมินผลจริงจะรวมคะแนนทำนายจาก 4 โมดาลิตี ได้แก่ **Joint**, **Bone**, **Joint-Motion**, และ **Bone-Motion**

---

## 4. การตั้งค่าการทดลองและชุดข้อมูล (Datasets & Implementation)

### 4.1 ชุดข้อมูลมาตรฐาน (3 Benchmarks)

| ชุดข้อมูล | จำนวนตัวอย่าง | จำนวนคลาส | ผู้แสดง | โปรโตคอลการประเมิน |
| :--- | :---: | :---: | :---: | :--- |
| **Northwestern-UCLA** | 1,494 | 10 | 10 | Cross-View (Train: มุมกล้อง 1–2, Test: มุมกล้อง 3) |
| **NTU RGB+D 60** | 56,880 | 60 | 40 | **X-Sub** (Train 20 / Test 20 คน), **X-View** (Train กล้อง 2–3 / Test กล้อง 1) |
| **NTU RGB+D 120** | 113,945 | 120 | 106 | **X-Sub** (Train 53 / Test 53 คน), **X-Set** (แบ่งตามเลข Setup ID คู่/คี่) |

### 4.2 รายละเอียดการเทรน (Implementation Details)
- **ฮาร์ดแวร์ / เฟรมเวิร์ก:** PyTorch บน NVIDIA GeForce RTX 3090 (1 การ์ด)
- **Loss & Optimizer:** Cross-Entropy Loss + SGD (Nesterov momentum = `0.9`)
- **Learning Rate:** เริ่มต้น `0.05` ลดลง `0.1×` ที่ epoch `110` และ `120`
- **Weight Decay:** `0.0004` (NTU RGB+D) / `0.0001` (Northwestern-UCLA)
- **Input & Batch Size:** ความยาว `64` เฟรม, batch size `64` (NTU RGB+D) / `16` (Northwestern-UCLA)
- **Hyperparameters ของโมดูลใหม่:** GAR ใช้ $G = 8$ กลุ่ม, $R = 4$ heads; IPSN ใช้ $\lambda = 0.1$, $p = 30\%$

---

## 5. ผลการทดลองและเปรียบเทียบกับวิธี SOTA

### 5.1 เปรียบเทียบประสิทธิภาพและความซับซ้อนของโมเดล (Tables 1–3)

#### ตารางเปรียบเทียบ NTU RGB+D 60 และ NTU RGB+D 120 (Top-1 Accuracy %)

| วิธี (Method) | ปี / แหล่งตีพิมพ์ | Params (M) | FLOPs (G) | NTU-60 X-Sub | NTU-60 X-View | NTU-120 X-Sub | NTU-120 X-Set |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ST-GCN [12] | AAAI'18 | 3.1 | 16.3 | 81.5 | 88.3 | 70.7 | 73.2 |
| 2s-AGCN [13] | CVPR'19 | 6.9 | 37.3 | 88.5 | 95.1 | 82.5 | 84.2 |
| DSTANet [50] | ACCV'20 | 3.5 | 16.2 | 91.5 | 96.4 | 86.6 | 89.0 |
| CTR-GCN [42] | ICCV'21 | 1.5 | 2.0 | 92.4 | **96.8** | 88.9 | 90.2 |
| HGCT [51] | ICME'22 | 0.9 | 1.5 | 92.2 | 96.5 | 89.2 | 90.6 |
| FG-STFormer [52] | ACCV'22 | – | – | 92.6 | 96.7 | 89.0 | 90.6 |
| FR Head [31] | CVPR'23 | 2.0 | – | 92.8 | **96.8** | 89.5 | 90.9 |
| MM-GCN [54] | WACV'23 | 0.9 | 0.8 | 90.8 | 95.2 | 86.3 | 87.5 |
| BlockGCNᵃ [16] | CVPR'24 | 1.4 | 1.8 | 92.9 | 96.7 | 90.1 | **91.4** |
| SelfGCN [15] | TIP'24 | 2.5 | 2.7 | **93.1** | 96.6 | 89.4 | 91.0 |
| LMA-GCN [55] | EAAI'24 | 0.1 | 1.1 | 88.2 | 95.0 | 83.2 | 84.1 |
| MADT-GCN [56] | EAAI'24 | 11.9 | 23.5 | 90.4 | 96.5 | 86.5 | 88.2 |
| LG-SGNet [57] | PR'25 | 1.7 | – | **93.1** | 96.7 | 89.4 | 91.0 |
| MTR-GCN [58] | Symmetry'25 | 1.37 | 1.65 | 92.8 | **96.8** | 89.6 | 90.8 |
| FD-GCN [59] | PR'26 | – | – | 92.8 | 96.7 | 89.4 | 90.7 |
| **PGGCN (Ours)** | **IMAVIS'27** | **1.8** | **1.8** | **93.1** | **96.8** | **90.3** | **91.4** |

> ᵃ ผลลัพธ์ของ BlockGCN ที่รันซ้ำในสภาพแวดล้อมเดียวกันของผู้วิจัย

#### ตารางเปรียบเทียบ Northwestern-UCLA (Top-1 Accuracy %)

| วิธี | CTR-GCN | InfoGCN | BlockGCNᵃ | FR Head | SAN-GCN | SelfGCN | LG-SGNet | MTR-GCN | FD-GCN | **PGGCN (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top-1 (%)** | 96.5 | 96.6 | 96.6 | 96.8 | 96.8 | 96.8 | 96.8 | 95.7 | **97.0** | **97.0** |

**ข้อสังเกตสำคัญ:**
- PGGCN ทำความแม่นยำสูงสุด (หรือเทียบเท่าสูงสุด) ใน **ทุก benchmark และทุกโปรโตคอล** พร้อมรักษาขนาดโมเดลที่กะทัดรัดเพียง **1.8M พารามิเตอร์ และ 1.8G FLOPs** (FLOPs เท่ากับ BlockGCN และเบากว่า 2s-AGCN ถึง ~20 เท่า)
- บนชุดข้อมูลขนาดใหญ่ **NTU RGB+D 120** ซึ่งมีถึง 120 คลาส PGGCN เหนือกว่า MTR-GCN (+0.7% / +0.6%) และ FD-GCN (+0.9% / +0.7%) อย่างชัดเจน

---

### 5.2 การทดลองตัดทอนองค์ประกอบ (Ablation Studies — NTU RGB+D 120 X-Sub, Bone Stream)

#### ผลของแต่ละโมดูล (Table 4)

| Baseline (BlockGCN) | + PGC | + GAR | Top-1 Accuracy (%) | ส่วนต่างเทียบ Baseline |
| :---: | :---: | :---: | :---: | :---: |
| ✓ | | | 87.6 | – |
| ✓ | ✓ | | 87.9 | +0.3% |
| ✓ | | ✓ | 87.8 | +0.2% |
| ✓ | ✓ | ✓ | **88.2** | **+0.6%** |

> **Synergy Effect:** การใส่ทั้ง PGC และ GAR พร้อมกันให้ผลเพิ่ม **+0.6%** ซึ่งสูงกว่าผลบวกแบบแยกเดี่ยว (+0.3% + +0.2% = +0.5%) แสดงให้เห็นว่าทั้งสองโมดูลทำงานเสริมกันได้อย่างแท้จริง (PGC สร้างกราฟที่สอดคล้องกับความหมายของท่าทางก่อนทำ spatial aggregation แล้ว GAR ปรับแต่งความสัมพันธ์ข้ามกลุ่ม channel ต่อเนื่อง)

#### การวิเคราะห์เชิงลึกด้วย Confusion Matrix: PGC vs. GAR

![Confusion Matrix PGC](images/pggcn/fig5_confusion_pgc.png)
*รูปที่ 5 (Fig. 5): เปรียบเทียบ Confusion Matrix บนกลุ่มท่าทางละเอียด (Fine-grained subset) ก่อนและหลังเพิ่มโมดูล PGC*

- **ผลของ PGC (Fig. 5):** ค่าเฉลี่ยความแม่นยำของกลุ่มท่าทางละเอียดเพิ่มขึ้นจาก **71.7% → 77.9% (+6.2%)**
  - `cutting nails (A75)`: 64% → **75%** (+11%)
  - `writing (A12)`: 50% → **58%** (+8%)
  - `take off a shoe (A17)`: 77% → **84%** (+7%)
  - `play magic cube (A84)`: 74% → **78%** (+4%)

![Confusion Matrix GAR](images/pggcn/fig6_confusion_gar.png)
*รูปที่ 6 (Fig. 6): เปรียบเทียบ Confusion Matrix บนกลุ่มท่าทางที่คล้ายคลึงกันทางความหมายและมีการจับวัตถุ ก่อนและหลังเพิ่มโมดูล GAR*

- **ผลของ GAR (Fig. 6):** ค่าเฉลี่ยความแม่นยำของกลุ่มท่าทางที่สับสนง่ายเพิ่มขึ้นจาก **63.2% → 68.4% (+5.2%)**
  - `staple book (A73)`: 41% → **47%** (+6%)
  - `take off a shoe (A17)`: 77% → **83%** (+6%)
  - `writing (A12)`: 50% → **56%** (+6%)
  - `counting money (A74)`: 61% → **66%** (+5%)
  - `cough (A41)` และ `eat meal (A2)`: เพิ่มขึ้น +4% ทั้งคู่

---

### 5.3 ความอ่อนไหวของพารามิเตอร์ใน IPSN (Tables 5 & 6)

| ค่า $\lambda$ (สัดส่วนของ Sparse Graph $\mathbf{A}_{imp}$) | `0.0` | **`0.1`** | `0.3` | `0.5` | `0.7` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy (%)** | 88.1 | **88.2** | 88.0 | 88.0 | 87.9 |

| ค่า $p$ (สัดส่วนขอบที่คงไว้ใน Top-$p$ Mask) | `10%` | **`30%`** | `50%` | `70%` | `100%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy (%)** | 87.9 | **88.2** | 88.0 | 88.0 | 87.8 |

- การตั้ง **$\lambda = 0.1$** และ **$p = 30\%$** ให้ผลลัพธ์ดีที่สุด (**88.2%**)
- หากเก็บขอบทั้งหมด ($p = 100\%$) ความแม่นยำจะลดลง 0.4% (เหลือ 87.8%) และหากเก็บน้อยเกินไป ($p = 10\%$) ก็จะเสียบริบทบางส่วน (เหลือ 87.9%) ยืนยันความสำคัญของการคัดกรองขอบสำคัญแบบพอเหมาะ

---

### 5.4 การวิเคราะห์เชิงภาพ (Per-Class Accuracy & t-SNE Visualization)

![Per-class Accuracy Comparison](images/pggcn/fig7_per_class_accuracy.png)
*รูปที่ 7 (Fig. 7): เปรียบเทียบความแม่นยำรายคลาสระหว่าง Baseline (BlockGCN) และ PGGCN บนชุดข้อมูล NTU RGB+D 60*

- จาก **Fig. 7** จะเห็นว่า PGGCN ไม่ได้เพิ่มความแม่นยำเท่ากันทุกคลาส แต่ **โดดเด่นเป็นพิเศษในท่าทางละเอียดที่แยกยาก** เช่น `writing`, `put on a shoe`, `check time (from watch)` และ `point to something` ส่วนท่าที่มีการเคลื่อนไหวชัดเจนอยู่แล้วอย่าง `jump up` และ `walking towards` ทำได้ถึง **100%**

![t-SNE Visualization](images/pggcn/fig8_tsne_embeddings.png)
*รูปที่ 8 (Fig. 8): ภาพ t-SNE ของ Feature Embeddings บน NTU RGB+D 120 (X-Sub) เปรียบเทียบ 4 คลาสที่ท้าทาย: ท่ามือละเอียด (`Drink water` vs `Brush teeth`) และท่าย้อนกลับตามเวลา (`Put on a shoe` vs `Take off a shoe`)*

- จาก **Fig. 8** พบว่าใน Baseline (ซ้าย) กลุ่มของทั้ง 4 คลาสยังมีการกระจายตัวสูงและอยู่ใกล้ชิดกันมาก (โดยเฉพาะคู่ท่าย้อนกลับอย่างใส่/ถอดรองเท้า) ขณะที่ **PGGCN (ขวา)** ทำให้กลุ่มข้อมูลภายในคลาสเดียวกัน **กระชับแน่นขึ้น (intra-class compactness)** และ **แยกออกจากกันชัดเจนขึ้น (inter-class separation)**

---

## 6. ข้อจำกัดและทิศทางการวิจัยในอนาคต (Limitations & Future Work)

ผู้วิจัยระบุข้อจำกัดสำคัญ 3 ประการที่ควรพิจารณาเมื่อนำไปใช้งานจริง:
1. **การขยายไปยังท่าทางที่ไม่เคยเห็น (Unseen Actions):** Class prototypes ถูกเรียนรู้จากคลาสที่กำหนดไว้ล่วงหน้าในชุดฝึกเท่านั้น ยังไม่มีการพิสูจน์ความสามารถในการถ่ายโอนไปยังคลาสใหม่ (zero-shot / few-shot)
2. **ความอ่อนไหวต่อคุณภาพพิกัดโครงกระดูก (Skeleton Quality Sensitivity):** โมเดลพึ่งพาพิกัดข้อต่อที่แม่นยำ อาจได้รับผลกระทบหากเกิดการบดบังรุนแรง (severe occlusion), ข้อต่อสูญหาย (missing joints), หรือความคลาดเคลื่อนจากตัวประมาณท่าทาง (pose-estimation errors)
3. **ต้นทุนการคำนวณบนอุปกรณ์ Edge:** แม้จำนวนพารามิเตอร์และ FLOPs จะน้อย (1.8M / 1.8G) แต่การสร้างกราฟแบบไดนามิกและ multi-head group interaction ยังเพิ่มจำนวน operation ที่ต้องปรับแต่งเพิ่มเติมสำหรับงาน edge deployment ที่ต้องการ latency ต่ำมาก

**ทิศทางในอนาคต:** ออกแบบโครงสร้างกราฟและ attention ที่เบาลง, เพิ่มความทนทานต่อโครงกระดูกที่มีสัญญาณรบกวนหรือไม่สมบูรณ์, และขยายสู่โจทย์ few-shot, cross-dataset และ online action recognition

---

## 7. ข้อสังเกตสำหรับการประยุกต์ใช้ในงานวิจัย WiFi CSI (Context Note)

หากนำแนวคิดจากงานวิจัยนี้มาต่อยอดในโปรเจกต์ **WiFi CSI Human Action Recognition**:
- **การใช้งานเป็น Downstream Classifier (CSI → 3D Pose → PGGCN):** หากระบบใช้ WiFi CSI ประมาณโครงกระดูกมนุษย์ (WiFi-based pose estimation) ก่อนส่งเข้าโมเดลจำแนกท่าทาง PGGCN เหมาะมากสำหรับการแยกแยะท่าทางที่คล้ายคลึงกัน แต่ต้องระวัง **ข้อจำกัดข้อที่ 2** เพราะพิกัด skeleton ที่ประมาณจาก WiFi CSI มักมี noise และ jitter สูงกว่า Kinect ซึ่งอาจกระทบต่อการคำนวณ Euclidean distance ใน Dynamic Topology Encoding (Persistent Homology) และ global pooling ใน PGC
- **การยืมแนวคิดสถาปัตยกรรมไปใช้กับสัญญาณ CSI โดยตรง:**
  - **PGC + IPSN:** สามารถประยุกต์ใช้ learnable class prototypes เพื่อสร้างกราฟความสัมพันธ์ระหว่าง *subcarriers / antennas* หรือ *spatial-temporal tokens* ให้ปรับเปลี่ยนตามประเภทท่าทางได้
  - **GAR:** แนวคิดการแบ่ง channel เป็นกลุ่มแล้วใช้ MHSA ($G \times G$) เพื่อหาความสัมพันธ์ข้ามกลุ่ม มีต้นทุนคำนวณต่ำมากและสามารถนำไปต่อท้าย CNN/GCN backbone สำหรับข้อมูล CSI เพื่อลดความซ้ำซ้อนระหว่างกลุ่ม feature ของ subcarrier ได้โดยตรง
