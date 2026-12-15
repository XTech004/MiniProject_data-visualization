# Project Poster Content & Chart Mapping (สำหรับวางลงเทมเพลตโปสเตอร์ใน Google Classroom)

> **คำแนะนำการใช้งาน:** คัดลอกข้อความแต่ละหัวข้อด้านล่างลงในกล่องข้อความของไฟล์ตัวอย่างโปสเตอร์ใน Classroom และแทรกภาพกราฟความละเอียดสูง 300 DPI จากโฟลเดอร์ `assets/charts/` (พื้นหลังสว่าง พิมพ์คมชัด ไม่ติดกรอบดำ)

---

## Header / ชื่อโครงงาน
- **ชื่อภาษาอังกฤษ:** Global Oil Market & War Volatility Monitor
- **ชื่อภาษาไทย:** การวิเคราะห์และพยากรณ์ผลกระทบความเสี่ยงสงคราม (Geopolitical Risk) ต่อตลาดน้ำมันดิบโลก Brent & WTI (1987–2026)
- **รายวิชา:** Mini Project 1: Data Visualization and Analytics (ภาคการศึกษาที่ 2/2569)
- **กลุ่มผู้ใช้งานเป้าหมาย:** นักลงทุนกองทุนพลังงาน, ผู้บริหารความเสี่ยงพอร์ตลงทุน และนักวิเคราะห์ตลาดสินค้าโภคภัณฑ์

---

## ส่วนที่ 1: วัตถุประสงค์ของโครงงาน (Project Objectives)
1. รวบรวมและเชื่อมโยงข้อมูลมาตรฐานระดับสถาบัน 3 แหล่ง ได้แก่ ราคาน้ำมันดิบ **Brent & WTI Spot (U.S. EIA)**, ดัชนีความเสี่ยงสงคราม **Geopolitical Risk Index (Caldara & Iacoviello / Federal Reserve)** และข้อมูลราคาสัญญาซื้อขายล่วงหน้า **Futures OHLCV** ครอบคลุมช่วงเกือบ 40 ปี (**1987–2026**, 8,454 วันทำการ / 475 เดือน)
2. วิเคราะห์รูปแบบการเปลี่ยนแปลงราคา ความผันผวน (Volatility Regimes) และโครงสร้างความสัมพันธ์ช่วงปกติเทียบช่วงสงครามผ่านกราฟหลัก 4 ประเภท (**Line Chart**, **Candlestick Chart**, **Comparative Correlation Heatmap**, และ **Pair Plot**)
3. พัฒนาและประเมินแบบจำลองพยากรณ์ราคาน้ำมันดิบ Brent แบบเรียงเวลา (**Zero Data Leakage**) เพื่อวัดว่าสัญญาณสงคราม GPR ช่วยเพิ่มความแม่นยำในการพยากรณ์ราคาและทิศทางตลาดได้หรือไม่
4. พัฒนา **Interactive Web Dashboard (Streamlit + Plotly)** ที่เปิดใช้งานได้จริงเพื่อช่วยนักลงทุนติดตามความเสี่ยงและจำลองสถานการณ์ GPR Shock

---

## ส่วนที่ 2: วิธีดำเนินงาน (Methodology)
1. **Data Collection & Cleaning:** ดึงข้อมูลจริงจาก EIA, Fed GPR และ Yahoo Finance; จัดแนววันทำการกับข่าวสงครามรายวันด้วย `merge_asof` (0 duplicate); บันทึกและป้องกันค่าผิดปกติกรณีราคา WTI ติดลบวันที่ 20 เม.ย. 2020 (`-$36.98/bbl`) ด้วย `wti_negative_flag`
2. **Feature Engineering:** คำนวณ `Brent–WTI Spread`, `30-Day Annualized Volatility`, แบ่ง 3 สภาวะตลาด (`Normal` < P75, `Elevated` P75–P90, `Oil Shock` ≥ P90), Monthly OHLC และ Lagged GPR Features (`t-1` ลงไป)
3. **EDA & Visualization:** วิเคราะห์ Event Study 6 สงครามใหญ่ (`T-30` ถึง `T+90` วันทำการ), Comparative Correlation Heatmap, Country GPR Heatmap, Pair Plot และ Candlestick Chart
4. **Time-Series Diagnostics & Forecasting:** ทดสอบ ADF Stationarity (Level `p = 0.2982` → Diff1 `p < 0.0001`, ยืนยัน `d = 1`), Seasonal Decomposition, ACF/PACF และเปรียบเทียบ 4 โมเดลบนช่วงทดสอบ 20% ล่าสุด (`2019–2026`, 94 เดือน): `Naive`, `ARIMA`, `SARIMAX + GPR`, `Gradient Boosting + GPR`
5. **Interactive Dashboard:** พัฒนา `app.py` (Streamlit + Plotly) พร้อม 4 KPIs, Sidebar Filters, 4 แท็บวิเคราะห์ และ GPR Shock Scenario Explorer

---

## ส่วนที่ 3: ข้อค้นพบที่สำคัญ (Key Findings)
- **Regime Shift ชัดเจนใน Correlation Heatmap:** ในสภาวะปกติ (`GPR < 114.5`) ความสัมพันธ์ระหว่าง GPR กับความผันผวนอยู่ที่ **`r = -0.18`** แต่เมื่อเข้าสู่ภาวะสงคราม (`GPR ≥ 114.5`) พุ่งขึ้นเป็น **`r = +0.57`** (`GPR Threats = +0.53`, `GPR Acts = +0.48`)
- **Supply Shock vs. Demand Shock (Event Study & Candlestick):**
  - สงครามอ่าวเปอร์เซีย (1990): Brent พุ่งสูงสุด **`+86.3%`** ใน 39 วันทำการ (Volatility สูงสุด `93.2%`)
  - สงครามรัสเซีย–ยูเครน (2022): Brent พุ่ง **`+31.5%`** ในเวลาเพียง **8 วันทำการ** (ทิ้งไส้เทียนบนยาวและ Volume พุ่งบน Candlestick Chart)
  - เหตุการณ์ 9/11 (2001): กระทบอุปสงค์การบิน ราคาลดลง `-10.9%` ใน 90 วัน แต่ Volatility พุ่งสูงถึง **`95.7%`**
- **Threats vs. Acts:** ในภาวะตึงเครียด `GPR Threats` สัมพันธ์กับผลตอบแทนรายเดือน (`r = +0.23`) ชัดกว่า `Acts` ขณะที่การปะทะจริง (`Acts`) ดึงให้ความผันผวนค้างสูงต่อเนื่อง
- **ผลแบบจำลองพยากรณ์ (Test 94 เดือน, 2019–2026):**
  - **ARIMA:** ค่าความคลาดเคลื่อนระดับราคาต่ำที่สุด (**MAE `$6.14`**, **RMSE `$8.54`**, **MAPE `8.57%`**)
  - **Gradient Boosting + GPR** & **SARIMAX + GPR:** ความแม่นยำทิศทางขึ้น/ลงสูงที่สุดร่วมกัน (**Directional Accuracy `58.51%`** เหนือกว่า ARIMA `57.45%`) โดย Gradient Boosting + GPR ทำ RMSE ได้อันดับ 2 (`$8.63` เหนือกว่า Naive `$8.73`)

---

## ส่วนที่ 4: ผลลัพธ์และคุณค่าของโครงงาน (Project Outcomes and Contributions)
- **เกณฑ์เฝ้าระวังสำหรับนักลงทุน:** เมื่อดัชนี GPR ทะลุระดับ **P75 (`≥ 115`)** ตลาดน้ำมันจะเข้าสู่ภาวะผันผวนตามข่าวสงครามสูง นักลงทุนควรปรับลดความเสี่ยงและเพิ่มการทำ Volatility Hedging
- **เครื่องมือใช้งานจริง (Deployable Artifacts):**
  - Google Colab Notebook (`MiniProject1_Oil_War_Analytics.ipynb`) พร้อมข้อมูลเปิดจาก GitHub ที่รันซ้ำได้ทันที
  - Interactive Streamlit Dashboard (`app.py`) ให้ผู้ใช้งานกรองช่วงสงคราม ดูกราฟแท่งเทียน/Heatmap/Pair Plot และทดลองเลื่อน **GPR Shock Multiplier** เพื่อประเมินราคาน้ำมันเดือนถัดไปได้ด้วยตนเอง

---

## ภาพกราฟแนะนำสำหรับวางบนโปสเตอร์ (`assets/charts/`, 300 DPI)
| ตำแหน่งบนโปสเตอร์ | ไฟล์ภาพ | จุดเด่นที่สื่อสาร |
|---|---|---|
| ภาพหลักด้านบน (Hero) | `assets/charts/01_trend_oil_gpr_timeline.png` | Line Chart แนวโน้มราคาน้ำมัน Brent/WTI ซ้อน GPR 1987–2026 |
| กล่อง Findings ซ้าย | `assets/charts/05a_correlation_heatmap_regime.png` | Comparative Correlation Heatmap พิสูจน์ Regime Shift (`-0.20 → +0.59`) |
| กล่อง Findings กลาง | `assets/charts/08_candlestick_war_ohlc.png` | Candlestick Chart (OHLCV) แสดงแรงเหวี่ยงช่วงสงครามรัสเซีย–ยูเครน |
| กล่อง Findings ขวา | `assets/charts/07_pair_plot.png` | Pair Plot แยกสีตามสภาวะตลาด Normal / Elevated / Oil Shock |
| กล่อง Forecasting | `assets/charts/09_forecast_comparison.png` | กราฟเทียบค่าจริงกับ 4 โมเดล + Feature Importance |
| QR Code มุมขวาล่าง | ลิงก์ GitHub Repo & ลิงก์ Streamlit Dashboard URL | ให้ผู้ชมสแกนเปิดแดชบอร์ดจริงและ Colab Notebook ได้ทันที |
