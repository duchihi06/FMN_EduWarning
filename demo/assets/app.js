/* ==========================================================================
   FMN_EduWarning — Interactive Analytics, 2D Hyperbox Lab & AI Predictor
   Powered by Real Trained Cascade FMNN Hyperboxes & HaUI Academic Regulations
   ========================================================================== */

(function () {
  "use strict";

  const D = window.FMN_PROJECT_DATA;
  if (!D) {
    console.error("Không tìm thấy dữ liệu window.FMN_PROJECT_DATA!");
    return;
  }

  const CLASS_NAMES = {
    6: "Xuất sắc",
    5: "Giỏi",
    4: "Khá",
    3: "Trung bình",
    2: "Yếu",
    1: "Kém"
  };

  const CLASS_COLORS = {
    6: "#7c3aed",
    5: "#16a34a",
    4: "#0284c7",
    3: "#64748b",
    2: "#d97706",
    1: "#dc2626"
  };

  const charts = {};
  let currentSemCohortView = "semester";
  let currentSweepTarget = "canhbao";
  let currentEvalSplit = "test";
  let hbLabMode = "real"; // 'real' | 'sim'
  let hbTestPoint = null; // normalized [x, y] or null
  let selectedRealBox = null;

  // =========================================================================
  // 0. UTILITIES & THEME MANAGEMENT
  // =========================================================================
  const fmtInt = (n) => Number(n).toLocaleString("vi-VN");
  const fmtPct = (n) => `${Number(n).toFixed(2)}%`;

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function themePalette() {
    const dark = isDark();
    return {
      text: dark ? "#cbd5e1" : "#334155",
      muted: dark ? "#94a3b8" : "#64748b",
      grid: dark ? "rgba(148, 163, 184, 0.14)" : "rgba(15, 23, 42, 0.08)",
      surface: dark ? "#16233a" : "#f8fafc",
      border: dark ? "#334155" : "#cbd5e1"
    };
  }

  function initTheme() {
    const saved = localStorage.getItem("fmn_theme");
    const btn = document.getElementById("themeToggleBtn");
    if (saved === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
      btn.textContent = "☀️";
    }
    btn.addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("fmn_theme", next);
      btn.textContent = next === "dark" ? "☀️" : "🌙";
      refreshAllChartsTheme();
      drawHyperboxLab();
      drawMembershipCurve();
    });
  }

  function initScrollSpy() {
    const links = Array.from(document.querySelectorAll(".nav-link"));
    const sections = links
      .map((a) => document.querySelector(a.getAttribute("href")))
      .filter(Boolean);

    window.addEventListener(
      "scroll",
      () => {
        const y = window.scrollY + 120;
        let currentId = sections[0]?.id;
        for (const sec of sections) {
          if (sec.offsetTop <= y) currentId = sec.id;
        }
        links.forEach((a) => {
          a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
        });
      },
      { passive: true }
    );
  }

  // =========================================================================
  // 1. HERO KPIs & PIPELINE STEPPER
  // =========================================================================
  function initHeroAndStepper() {
    document.getElementById("kpiCleanRows").textContent = fmtInt(D.meta.clean_records);
    document.getElementById("kpiImbalance").textContent = fmtPct(D.meta.warning_pct);
    document.getElementById("kpiBestParams").textContent = `${D.model_config.theta_hl} | ${D.model_config.theta_cb}`;
    document.getElementById("kpiBoxesCount").textContent = fmtInt(D.model_config.total_boxes_count);
    document.getElementById("kpiTrainF1").textContent = fmtPct(D.evaluation.train_cb.f1_macro);
    document.getElementById("kpiTestF1").textContent = fmtPct(D.evaluation.test_cb.f1_macro);

    const jStats = D.model_config.stage2_jitter_stats;
    const stepContents = [
      {
        title: "Giai đoạn 1: Tiền xử lý, Khử trùng lặp & Chia tách Phân tầng Kép (`code/Tienxl.ipynb`)",
        html: `
          <div class="grid-2">
            <div>
              <p style="margin-top:0;">Đọc và chuẩn hóa 2 nguồn CSV gốc từ Phòng Đào tạo (<code>21,878 + 25,985 = 47,863</code> bản ghi):</p>
              <ul style="padding-left:18px; margin:0;">
                <li>Loại bỏ 2 dòng tiêu đề thừa (<code>header=2</code>) và cột <code>Lớp</code> bị khuyết &gt;84% dữ liệu.</li>
                <li>Chuẩn hóa khoảng trắng &amp; đồng nhất tên <strong>47 ngành đào tạo</strong> (ví dụ: <em>Công nghệ kỹ thuật Cơ khí</em> &rarr; <em>Công nghệ kỹ thuật cơ khí</em>).</li>
                <li>Kiểm tra miền giá trị hợp lệ (<code>0 &le; TBC HK, TBC TL &le; 4.0</code>) và loại bỏ <strong>4 bản ghi lỗi</strong> toàn bộ chỉ số học tập bằng 0.</li>
                <li>Khử triệt để <strong>22,896 bản ghi trùng lặp</strong>, thu được <strong>24,963 hồ sơ sạch</strong>.</li>
              </ul>
            </div>
            <div class="callout callout-info">
              <div>
                <strong>Chiến lược Chia tách Phân tầng Kép (Double-Stratified 80/20):</strong><br/>
                Sử dụng khóa kết hợp <code>stratify_key = Học_lực + '_' + Cảnh_báo</code> với <code>random_state=42</code> để chia cố định vào cột <code>split</code>:<br/>
                • <strong>Tập Train (80%):</strong> <code>${fmtInt(D.meta.train_records)}</code> mẫu (gồm <code>${fmtInt(D.meta.train_warnings)}</code> ca Cảnh báo = <code>1.84%</code>).<br/>
                • <strong>Tập Test (20%):</strong> <code>${fmtInt(D.meta.test_records)}</code> mẫu (gồm <code>${fmtInt(D.meta.test_warnings)}</code> ca Cảnh báo = <code>1.84%</code>) — niêm phong làm đề thi độc lập cuối cùng.
              </div>
            </div>
          </div>`
      },
      {
        title: "Giai đoạn 2: Tối ưu Siêu tham số bằng 10-Fold Stratified CV (`code/StratifiedKFold.ipynb`)",
        html: `
          <div class="grid-2">
            <div>
              <p style="margin-top:0;">Để tìm kích thước hộp tối đa <code>θ (theta)</code> và độ nhạy mờ <code>γ (gamma)</code> mà <strong>không gây rò rỉ dữ liệu (Data Leakage)</strong> từ tập Test:</p>
              <ul style="padding-left:18px; margin:0;">
                <li>Chỉ lấy tập <strong>Train (${fmtInt(D.meta.train_records)} mẫu)</strong> chia thành <strong>10 Fold phân tầng</strong> (mỗi Fold ~1,997 SV có đúng ~37 SV Cảnh báo).</li>
                <li>Tối ưu riêng biệt cho 2 bài toán: <code>THETA_HOCLUC</code> (Stage 1) và <code>THETA_CANHBAO</code> (Stage 2, có trọng số bất đối xứng <code>0.8θ / 1.2θ</code>).</li>
                <li>Tự động xuất bảng điểm trung bình 10 vòng (<code>TB 10-F &plusmn; Std</code>) vào thư mục <code>results/</code>.</li>
              </ul>
            </div>
            <div class="callout callout-safe">
              <div>
                <strong>Kết quả Quét Tự động <code>find_best_params()</code> theo F1-Score cao nhất:</strong><br/>
                • <strong>Stage 1 (Học lực):</strong> <code>θ_hl = 0.18, γ_hl = 1.0</code> đạt <strong>F1 (TB 10-F) = 98.08%</strong> (~179.7 hộp mờ).<br/>
                • <strong>Stage 2 (Cảnh báo):</strong> <code>θ_cb = 0.12, γ_cb = 1.0</code> đạt <strong>F1 (TB 10-F) = 96.03%</strong> (cao nhất trong các cấu hình thử nghiệm).
              </div>
            </div>
          </div>`
      },
      {
        title: "Giai đoạn 3: Huấn luyện Kiến trúc Liên hoàn Cascade FMNN + Jittering (`code/FMN_EduWarning.ipynb`)",
        html: `
          <div class="grid-2">
            <div>
              <p style="margin-top:0;">Mô hình <code>AcademicWarningPipeline</code> giải quyết mất cân bằng lớp <code>98.16% vs 1.84%</code> qua chuỗi lọc thông minh:</p>
              <ul style="padding-left:18px; margin:0;">
                <li><strong>Stage 1 (<code>model_hocluc</code>):</strong> Học trên toàn bộ ${fmtInt(D.meta.train_records)} mẫu Train &rarr; hình thành <strong>${D.model_config.hl_boxes_count} siêu hộp mờ</strong> phân loại 6 mức Học lực.</li>
                <li><strong>Cổng lọc Yếu/Kém (<code>Học lực &le; 2</code>):</strong> Cô lập đúng <strong>${fmtInt(jStats.low_students_total)}</strong> sinh viên nhóm nguy cơ (${fmtInt(jStats.low_warning_orig)} Cảnh báo vs ${fmtInt(jStats.low_normal_orig)} Bình thường).</li>
                <li><strong>Gaussian Jittering (&times;6):</strong> Nhân bản có nhiễu nhẹ nhóm Cảnh báo từ <code>${fmtInt(jStats.low_warning_orig)}</code> lên <code>${fmtInt(jStats.low_warning_after_jitter)}</code> mẫu (giữ nguyên giá trị 0 cho <code>TBC HK=0</code> và <code>TC F=0</code>), nâng tổng mẫu huấn luyện Stage 2 lên <code>${fmtInt(jStats.stage2_total_samples)}</code> mẫu cân bằng!</li>
              </ul>
            </div>
            <div class="callout callout-warn">
              <div>
                <strong>Cơ chế Co hộp Khử Chồng lấn (Overlap Test &amp; Contraction):</strong><br/>
                Mỗi khi một siêu hộp mờ mở rộng, thuật toán kiểm tra 4 trường hợp giao cắt trên cả 5 chiều với các hộp khác nhãn và <strong>co mép biên tại chiều chồng lấn nhỏ nhất (<code>δ</code>)</strong>, tạo ra <strong>${D.model_config.cb_boxes_count} hộp Cảnh báo</strong> tách bạch sắc nét.
              </div>
            </div>
          </div>`
      },
      {
        title: "Giai đoạn 4: Giải mã Luật Hộp trắng IF-THEN & Đối chiếu Quy chế ĐHCNHN",
        html: `
          <div class="grid-2">
            <div>
              <p style="margin-top:0;">Khác hoàn toàn các mô hình "hộp đen" (Deep Learning / XGBoost), mỗi siêu hộp mờ <code>[v, w]</code> được phi chuẩn hóa ngược về đơn vị điểm thực tế:</p>
              <div class="rule-card rule-danger" style="margin-bottom:0;">
                <div class="rule-code">real_v = v &times; (x_max - x_min) + x_min &nbsp;|&nbsp; real_w = w &times; (x_max - x_min) + x_min<br/>
                &rArr; NẾU (0.00 &le; TBC HK &le; 0.78) VÀ (0.45 &le; TBC TL &le; 1.15) VÀ ... THÌ Cảnh báo học tập</div>
              </div>
            </div>
            <div class="callout callout-safe">
              <div>
                <strong>Tích hợp Luật Dự phòng Nghiệp vụ HaUI (<code>Fallback Rules</code>):</strong><br/>
                • Nhận diện chính xác <strong>SV nghỉ học tạm thời / bảo lưu</strong> (<code>TBC HK = 0, TC F = 0, TC Đạt &gt; 0</code> — Điều 14) để không báo động nhầm.<br/>
                • Bắt chặt các ngưỡng cứng <strong>Điều 11 Khoản 1a, 1b</strong>, cảnh báo sớm <strong>Buộc thôi học lần 2 liên tiếp (Khoản 2a)</strong> và nguy cơ <strong>Hạ bậc bằng tốt nghiệp khi học lại &gt; 5% tổng tín chỉ (Điều 13 Khoản 4a)</strong>.
              </div>
            </div>
          </div>`
      }
    ];

    const detailBox = document.getElementById("pipelineStepDetail");
    const stepBtns = document.querySelectorAll(".step-tab");

    function renderStep(idx) {
      stepBtns.forEach((b, i) => b.classList.toggle("active", i === idx));
      detailBox.innerHTML = `<h3 style="margin:0 0 12px; font-size:16.5px; color:var(--brand-primary);">${stepContents[idx].title}</h3>${stepContents[idx].html}`;
    }

    stepBtns.forEach((btn) => {
      btn.addEventListener("click", () => renderStep(Number(btn.dataset.step)));
    });
    renderStep(0);
  }

  // =========================================================================
  // 2. HAUI ACADEMIC REGULATION TABS & MINI CALCULATORS
  // =========================================================================
  function initRegulationModule() {
    const regBtns = document.querySelectorAll("[data-regtab]");
    regBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.regtab;
        regBtns.forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll("#quy-che .tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `reg-${target}`);
        });
      });
    });

    // Quick Course Score & Zero-Tolerance Exam Calculator (Điều 8 K6e & Điều 9 K2, K4)
    const txEl = document.getElementById("quickScoreTx");
    const gkEl = document.getElementById("quickScoreGk");
    const ckEl = document.getElementById("quickScoreCk");
    const vangEl = document.getElementById("quickVangPct");
    const outEl = document.getElementById("quickScoreOutput");

    function updateQuickScore() {
      const tx = Math.min(10, Math.max(0, parseFloat(txEl.value) || 0));
      const gk = Math.min(10, Math.max(0, parseFloat(gkEl.value) || 0));
      const ck = Math.min(10, Math.max(0, parseFloat(ckEl.value) || 0));
      const vang = Math.min(100, Math.max(0, parseFloat(vangEl.value) || 0));

      if (vang > 30) {
        outEl.className = "callout callout-danger";
        outEl.innerHTML = `<div><strong>❌ CẤM THI KẾT THÚC HỌC PHẦN (Điều 8 Khoản 6e):</strong><br/>Vắng mặt <strong>${vang}% &gt; 30%</strong> thời lượng quy định &rarr; Không được dự thi cuối kỳ, nhận điểm <strong>F (0.0 hệ 4)</strong> và phải đăng ký học lại!</div>`;
        return;
      }

      const tbTrongKy = Math.round(((tx * 1 + gk * 2) / 3) * 10) / 10;
      const ckRounded = Math.round(ck * 2) / 2;

      if (ckRounded === 0) {
        outEl.className = "callout callout-danger";
        outEl.innerHTML = `<div><strong>❌ ĐIỂM LIỆT THI KẾT THÚC HỌC PHẦN (Điều 9 Khoản 4 — QĐ 666/2023):</strong><br/>Dù điểm TB quá trình đạt <strong>${tbTrongKy.toFixed(1)}</strong>, nhưng điểm thi kết thúc học phần bằng <strong>0 (điểm liệt)</strong> &rarr; Điểm học phần buộc nhận <strong>0.0 (Điểm chữ F)</strong>!</div>`;
        return;
      }

      const hp10 = Math.round(((tbTrongKy * 1 + ckRounded * 2) / 3) * 10) / 10;
      let letter = "F", gpa4 = 0.0;
      if (hp10 >= 8.5) { letter = "A"; gpa4 = 4.0; }
      else if (hp10 >= 7.7) { letter = "B+"; gpa4 = 3.5; }
      else if (hp10 >= 7.0) { letter = "B"; gpa4 = 3.0; }
      else if (hp10 >= 6.2) { letter = "C+"; gpa4 = 2.5; }
      else if (hp10 >= 5.5) { letter = "C"; gpa4 = 2.0; }
      else if (hp10 >= 4.7) { letter = "D+"; gpa4 = 1.5; }
      else if (hp10 >= 4.0) { letter = "D"; gpa4 = 1.0; }

      outEl.className = letter === "F" ? "callout callout-danger" : (gpa4 <= 1.5 ? "callout callout-warn" : "callout callout-safe");
      outEl.innerHTML = `<div>
        <strong>Kết quả Quy đổi Học phần (Điều 9 &amp; Điều 10):</strong><br/>
        • Điểm TB trong kỳ: <code class="mono">${tbTrongKy.toFixed(1)}</code> &bull; Thi cuối kỳ: <code class="mono">${ckRounded.toFixed(1)}</code> (Vắng ${vang}% &le; 30% hợp lệ)<br/>
        • Tổng kết Hệ 10: <strong><code class="mono">${hp10.toFixed(1)}</code></strong> &rArr; Điểm chữ: <strong>${letter}</strong> &rArr; Hệ 4: <strong><code class="mono">${gpa4.toFixed(1)}</code></strong>
        ${letter === "F" ? " <em>(Không đạt — tăng Số TC F!)</em>" : ""}
      </div>`;
    }

    [txEl, gkEl, ckEl, vangEl].forEach((el) => el.addEventListener("input", updateQuickScore));
    updateQuickScore();

    // 5% Retake Degree Downgrade Calculator (Điều 13 Khoản 4a)
    const totCrEl = document.getElementById("degTotalCredits");
    const retCrEl = document.getElementById("degRetakeCredits");
    const degResEl = document.getElementById("degCheckResult");

    function updateDegreeCheck() {
      const klct = Math.max(100, parseFloat(totCrEl.value) || 135);
      const retake = Math.max(0, parseFloat(retCrEl.value) || 0);
      const limit5Pct = klct * 0.05;
      const pct = (retake / klct) * 100;

      if (retake > limit5Pct) {
        degResEl.className = "callout callout-danger";
        degResEl.innerHTML = `<div>
          <strong>⚠️ VI PHẠM NGƯỠNG 5% HẠ BẬC BẰNG (Điều 13 Khoản 4a):</strong><br/>
          Tổng tín chỉ học lại = <strong>${retake} TC</strong> (chiếm <strong>${pct.toFixed(2)}% &gt; 5.00%</strong>, vượt ngưỡng tối đa <code>${limit5Pct.toFixed(2)} TC</code>).<br/>
          &rArr; Nếu <code>TBC TL</code> toàn khóa đạt loại <strong>Xuất sắc</strong> sẽ bị hạ xuống <strong>Giỏi</strong>; nếu đạt loại <strong>Giỏi</strong> sẽ bị hạ xuống <strong>Khá</strong>!
        </div>`;
      } else {
        degResEl.className = "callout callout-safe";
        degResEl.innerHTML = `<div>
          <strong>✅ AN TOÀN HẠNG BẰNG TỐT NGHIỆP (Điều 13 Khoản 4a):</strong><br/>
          Tổng tín chỉ học lại = <strong>${retake} TC</strong> (chiếm <strong>${pct.toFixed(2)}% &le; 5.00%</strong>, giới hạn cho phép tối đa <code>${Math.floor(limit5Pct)} TC</code> / <code>${limit5Pct.toFixed(2)} TC</code>).<br/>
          &rArr; Được giữ nguyên hạng bằng <strong>Giỏi / Xuất sắc</strong> nếu không bị kỷ luật từ mức cảnh cáo trở lên.
        </div>`;
      }
    }

    [totCrEl, retCrEl].forEach((el) => el.addEventListener("input", updateDegreeCheck));
    updateDegreeCheck();
  }

  // =========================================================================
  // 3. 2D HYPERBOX LAB & SIMPSON MEMBERSHIP VISUALIZER
  // =========================================================================
  function denormVal(normVal, dimIdx) {
    const minV = D.model_config.x_min[dimIdx];
    const maxV = D.model_config.x_max[dimIdx];
    return normVal * (maxV - minV) + minV;
  }

  function formatBoxRule(box, stage) {
    const fNames = D.model_config.feature_names;
    const conds = fNames.map((fn, i) => {
      const rv = denormVal(box.v[i], i);
      const rw = denormVal(box.w[i], i);
      const isInt = i >= 2;
      const sV = isInt ? Math.round(rv) : rv.toFixed(2);
      const sW = isInt ? Math.round(rw) : rw.toFixed(2);
      return `${sV} &le; ${fn} &le; ${sW}`;
    });
    const outLabel = stage === "canhbao"
      ? (box.label === 1 ? "Cảnh báo học tập (1)" : "Bình thường (0)")
      : `${CLASS_NAMES[box.label]} (Mã ${box.label})`;
    return `NẾU (${conds.join(") VÀ (")}) THÌ Kết quả = ${outLabel}`;
  }

  function calc2DMembership(px, py, vx, vy, wx, wy, gamma) {
    const uX = Math.min(1, Math.max(0, gamma * (px - wx)));
    const lX = Math.min(1, Math.max(0, gamma * (vx - px)));
    const uY = Math.min(1, Math.max(0, gamma * (py - wy)));
    const lY = Math.min(1, Math.max(0, gamma * (vy - py)));
    return ((1 - uX) + (1 - lX) + (1 - uY) + (1 - lY)) / 4.0;
  }

  function drawHyperboxLab() {
    const canvas = document.getElementById("hyperboxCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pad = { l: 54, r: 22, t: 22, b: 44 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const pal = themePalette();

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = pal.surface;
    ctx.fillRect(0, 0, W, H);

    const toCanvasX = (nx) => pad.l + nx * plotW;
    const toCanvasY = (ny) => pad.t + (1 - ny) * plotH;

    // Grid lines
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    ctx.font = "11.5px 'JetBrains Mono', monospace";
    ctx.fillStyle = pal.muted;

    let dimX = Number(document.getElementById("hbAxisX").value);
    let dimY = Number(document.getElementById("hbAxisY").value);
    if (hbLabMode === "sim") {
      dimX = 0; dimY = 1;
    }

    for (let s = 0; s <= 4; s++) {
      const frac = s / 4;
      const cx = toCanvasX(frac);
      const cy = toCanvasY(frac);
      ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, H - pad.b); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pad.l, cy); ctx.lineTo(W - pad.r, cy); ctx.stroke();

      const realX = denormVal(frac, dimX);
      const realY = denormVal(frac, dimY);
      ctx.textAlign = "center";
      ctx.fillText(dimX >= 2 ? Math.round(realX) : realX.toFixed(1), cx, H - pad.b + 16);
      ctx.textAlign = "right";
      ctx.fillText(dimY >= 2 ? Math.round(realY) : realY.toFixed(1), pad.l - 8, cy + 4);
    }

    // Axis titles
    ctx.fillStyle = pal.text;
    ctx.font = "bold 12.5px 'Be Vietnam Pro', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(D.model_config.feature_names[dimX], pad.l + plotW / 2, H - 8);
    ctx.save();
    ctx.translate(15, pad.t + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(D.model_config.feature_names[dimY], 0, 0);
    ctx.restore();

    const inspector = document.getElementById("hbInspectorPanel");

    if (hbLabMode === "real") {
      const stage = document.getElementById("hbStageSelect").value;
      const limit = Number(document.getElementById("hbMaxBoxes").value);
      const allBoxes = D.hyperboxes[stage];
      const sorted = [...allBoxes].sort((a, b) => b.count - a.count).slice(0, limit);
      const gamma = stage === "canhbao" ? D.model_config.gamma_cb : D.model_config.gamma_hl;

      let bestBox = sorted[0];
      let bestScore = -1;

      if (hbTestPoint) {
        sorted.forEach((b) => {
          const sc = calc2DMembership(hbTestPoint[0], hbTestPoint[1], b.v[dimX], b.v[dimY], b.w[dimX], b.w[dimY], gamma);
          if (sc > bestScore) {
            bestScore = sc;
            bestBox = b;
          }
        });
      } else if (selectedRealBox && allBoxes.some((b) => b.id === selectedRealBox.id)) {
        bestBox = selectedRealBox;
      }

      sorted.forEach((b) => {
        const x1 = toCanvasX(b.v[dimX]);
        const x2 = toCanvasX(b.w[dimX]);
        const y1 = toCanvasY(b.w[dimY]);
        const y2 = toCanvasY(b.v[dimY]);
        const bw = Math.max(4, x2 - x1);
        const bh = Math.max(4, y2 - y1);

        const color = stage === "canhbao"
          ? (b.label === 1 ? "#dc2626" : "#2563eb")
          : CLASS_COLORS[b.label];
        const isWinner = bestBox && b.id === bestBox.id;

        ctx.fillStyle = color + (isWinner ? "44" : "18");
        ctx.strokeStyle = color;
        ctx.lineWidth = isWinner ? 2.6 : 1.1;
        ctx.fillRect(x1 - (bw === 4 ? 2 : 0), y1 - (bh === 4 ? 2 : 0), bw, bh);
        ctx.strokeRect(x1 - (bw === 4 ? 2 : 0), y1 - (bh === 4 ? 2 : 0), bw, bh);
      });

      if (hbTestPoint && bestBox) {
        const px = toCanvasX(hbTestPoint[0]);
        const py = toCanvasY(hbTestPoint[1]);
        const cx = toCanvasX((bestBox.v[dimX] + bestBox.w[dimX]) / 2);
        const cy = toCanvasY((bestBox.v[dimY] + bestBox.w[dimY]) / 2);

        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(cx, cy); ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = "#f59e0b";
        ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.stroke();
      }

      if (bestBox) {
        const lblText = stage === "canhbao"
          ? (bestBox.label === 1 ? "🚨 Cảnh báo học tập (1)" : "✅ Bình thường (0)")
          : `🎓 Học lực: ${CLASS_NAMES[bestBox.label]} (Mã ${bestBox.label})`;
        inspector.innerHTML = `<div>
          <strong>Đang tiêu điểm: Siêu hộp mờ <code>#${bestBox.id}</code> — ${lblText}</strong> (Bao phủ <code>N = ${bestBox.count}</code> mẫu)<br/>
          ${hbTestPoint ? `<span style="color:var(--brand-primary); font-weight:700;">• Độ khớp mờ 2D tại vị trí nhấp chuột: ${(bestScore * 100).toFixed(2)}%</span><br/>` : ""}
          <div class="rule-code" style="margin-top:6px;">${formatBoxRule(bestBox, stage)}</div>
        </div>`;
      }
    } else {
      // Interactive Synthetic Simulation of Theta Expansion & Overlap Contraction
      const theta = parseFloat(document.getElementById("simThetaSlider").value);
      const gamma = parseFloat(document.getElementById("simGammaSlider").value);

      const synthPoints = [
        { x: 0.10, y: 0.14, c: 1 }, { x: 0.16, y: 0.22, c: 1 }, { x: 0.21, y: 0.18, c: 1 },
        { x: 0.06, y: 0.26, c: 1 }, { x: 0.24, y: 0.30, c: 1 }, { x: 0.18, y: 0.33, c: 1 },
        { x: 0.29, y: 0.36, c: 0 }, { x: 0.38, y: 0.44, c: 0 }, { x: 0.52, y: 0.58, c: 0 },
        { x: 0.64, y: 0.68, c: 0 }, { x: 0.75, y: 0.78, c: 0 }, { x: 0.84, y: 0.86, c: 0 },
        { x: 0.45, y: 0.50, c: 0 }
      ];

      // Run real 2D FMNN expansion + overlap contraction on synthPoints
      const boxes = [];
      synthPoints.forEach((pt) => {
        const same = boxes.filter((b) => b.c === pt.c);
        same.sort((a, b) => calc2DMembership(pt.x, pt.y, a.vx, a.vy, a.wx, a.wy, gamma) - calc2DMembership(pt.x, pt.y, b.vx, b.vy, b.wx, b.wy, gamma)).reverse();
        let expanded = null;
        for (const b of same) {
          const nvx = Math.min(b.vx, pt.x), nwx = Math.max(b.wx, pt.x);
          const nvy = Math.min(b.vy, pt.y), nwy = Math.max(b.wy, pt.y);
          if ((nwx - nvx) + (nwy - nvy) <= 2 * theta + 1e-9) {
            b.vx = nvx; b.wx = nwx; b.vy = nvy; b.wy = nwy; b.n++;
            expanded = b;
            break;
          }
        }
        if (!expanded) {
          expanded = { id: boxes.length, vx: pt.x, wx: pt.x, vy: pt.y, wy: pt.y, c: pt.c, n: 1 };
          boxes.push(expanded);
        }
        // Contraction check against opposite class
        boxes.forEach((ob) => {
          if (ob.c !== expanded.c) {
            const ox = Math.min(expanded.wx, ob.wx) - Math.max(expanded.vx, ob.vx);
            const oy = Math.min(expanded.wy, ob.wy) - Math.max(expanded.vy, ob.vy);
            if (ox > 0 && oy > 0) {
              if (ox <= oy) {
                const mid = (Math.min(expanded.wx, ob.wx) + Math.max(expanded.vx, ob.vx)) / 2;
                if (expanded.vx < ob.vx) { expanded.wx = mid; ob.vx = mid; } else { ob.wx = mid; expanded.vx = mid; }
              } else {
                const mid = (Math.min(expanded.wy, ob.wy) + Math.max(expanded.vy, ob.vy)) / 2;
                if (expanded.vy < ob.vy) { expanded.wy = mid; ob.vy = mid; } else { ob.wy = mid; expanded.vy = mid; }
              }
            }
          }
        });
      });

      const tp = hbTestPoint || [0.23, 0.27];
      let winB = boxes[0], winS = -1;
      boxes.forEach((b) => {
        const sc = calc2DMembership(tp[0], tp[1], b.vx, b.vy, b.wx, b.wy, gamma);
        if (sc > winS) { winS = sc; winB = b; }
      });

      boxes.forEach((b) => {
        const x1 = toCanvasX(b.vx), x2 = toCanvasX(b.wx);
        const y1 = toCanvasY(b.wy), y2 = toCanvasY(b.vy);
        const bw = Math.max(6, x2 - x1), bh = Math.max(6, y2 - y1);
        const col = b.c === 1 ? "#dc2626" : "#2563eb";
        const isW = b.id === winB.id;
        ctx.fillStyle = col + (isW ? "3d" : "1c");
        ctx.strokeStyle = col;
        ctx.lineWidth = isW ? 2.6 : 1.4;
        ctx.fillRect(x1, y1, bw, bh);
        ctx.strokeRect(x1, y1, bw, bh);
      });

      synthPoints.forEach((pt) => {
        ctx.fillStyle = pt.c === 1 ? "#dc2626" : "#2563eb";
        ctx.beginPath();
        ctx.arc(toCanvasX(pt.x), toCanvasY(pt.y), 4.2, 0, Math.PI * 2);
        ctx.fill();
      });

      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(toCanvasX(tp[0]), toCanvasY(tp[1]), 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.stroke();

      inspector.innerHTML = `<div>
        <strong>Kết quả Mô phỏng Co giãn Hộp mờ với <code>θ = ${theta.toFixed(2)}</code>, <code>γ = ${gamma.toFixed(2)}</code>:</strong><br/>
        • Số lượng siêu hộp mờ sinh ra: <strong>${boxes.length} hộp</strong> (${theta <= 0.14 ? "θ nhỏ &rarr; nhiều hộp chi tiết bám sát biên" : theta >= 0.28 ? "θ lớn &rarr; ít hộp lớn, đã kích hoạt co biên khử chồng lấn!" : "θ cân bằng tối ưu"}).<br/>
        • Điểm kiểm tra vàng <code>x = (${(tp[0]*4).toFixed(2)}, ${(tp[1]*4).toFixed(2)})</code> khớp mạnh nhất với <strong>Hộp #${winB.id} (${winB.c === 1 ? "Cảnh báo" : "Bình thường"})</strong> với độ thuộc mờ <strong><code>${(winS * 100).toFixed(2)}%</code></strong>.
      </div>`;
    }
  }

  function drawMembershipCurve() {
    const canvas = document.getElementById("membershipCurveCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const pad = { l: 42, r: 18, t: 18, b: 30 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const pal = themePalette();

    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = pal.surface;
    ctx.fillRect(0, 0, W, H);

    const gamma = hbLabMode === "sim"
      ? parseFloat(document.getElementById("simGammaSlider").value)
      : 1.0;

    const v = 0.32, w = 0.68;
    const toX = (x) => pad.l + x * pw;
    const toY = (m) => pad.t + (1 - m) * ph;

    // Shaded core [v, w]
    ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
    ctx.fillRect(toX(v), pad.t, toX(w) - toX(v), ph);

    ctx.strokeStyle = pal.grid;
    ctx.beginPath();
    ctx.moveTo(pad.l, toY(1)); ctx.lineTo(W - pad.r, toY(1));
    ctx.moveTo(pad.l, toY(0.5)); ctx.lineTo(W - pad.r, toY(0.5));
    ctx.moveTo(pad.l, toY(0)); ctx.lineTo(W - pad.r, toY(0));
    ctx.stroke();

    // Draw reference gamma=1.0 dashed if sim gamma != 1
    const drawRamp = (g, color, dashed) => {
      ctx.save();
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 1.5 : 2.8;
      ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const x = i / 100;
        const u = Math.min(1, Math.max(0, g * (x - w)));
        const l = Math.min(1, Math.max(0, g * (v - x)));
        const mem = ((1 - u) + (1 - l)) / 2.0;
        if (i === 0) ctx.moveTo(toX(x), toY(mem));
        else ctx.lineTo(toX(x), toY(mem));
      }
      ctx.stroke();
      ctx.restore();
    };

    if (Math.abs(gamma - 1.0) > 0.01) drawRamp(1.0, pal.muted, true);
    drawRamp(gamma, "#2563eb", false);

    ctx.fillStyle = pal.text;
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText("1.0", 12, toY(1) + 4);
    ctx.fillText("0.5", 12, toY(0.5) + 4);
    ctx.fillText(`v=${v}`, toX(v) - 18, H - 9);
    ctx.fillText(`w=${w}`, toX(w) - 18, H - 9);
    ctx.fillText(`γ = ${gamma.toFixed(2)} (Đỉnh bằng 1.0 trong [v, w])`, pad.l + 10, pad.t + 14);
  }

  function initHyperboxLab() {
    const canvas = document.getElementById("hyperboxCanvas");
    document.getElementById("hbModeReal").addEventListener("click", (e) => {
      hbLabMode = "real";
      e.target.classList.add("active");
      document.getElementById("hbModeSim").classList.remove("active");
      document.getElementById("realHbControls").style.display = "flex";
      document.getElementById("simHbControls").style.display = "none";
      drawHyperboxLab();
      drawMembershipCurve();
    });

    document.getElementById("hbModeSim").addEventListener("click", (e) => {
      hbLabMode = "sim";
      e.target.classList.add("active");
      document.getElementById("hbModeReal").classList.remove("active");
      document.getElementById("realHbControls").style.display = "none";
      document.getElementById("simHbControls").style.display = "block";
      drawHyperboxLab();
      drawMembershipCurve();
    });

    ["hbStageSelect", "hbAxisX", "hbAxisY", "hbMaxBoxes"].forEach((id) => {
      document.getElementById(id).addEventListener("change", () => {
        drawHyperboxLab();
      });
    });

    document.getElementById("simThetaSlider").addEventListener("input", (e) => {
      document.getElementById("simThetaVal").textContent = Number(e.target.value).toFixed(2);
      drawHyperboxLab();
    });

    document.getElementById("simGammaSlider").addEventListener("input", (e) => {
      document.getElementById("simGammaVal").textContent = Number(e.target.value).toFixed(2);
      drawHyperboxLab();
      drawMembershipCurve();
    });

    canvas.addEventListener("click", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const sx = (ev.clientX - rect.left) * (canvas.width / rect.width);
      const sy = (ev.clientY - rect.top) * (canvas.height / rect.height);
      const pad = { l: 54, r: 22, t: 22, b: 44 };
      const nx = Math.min(1, Math.max(0, (sx - pad.l) / (canvas.width - pad.l - pad.r)));
      const ny = Math.min(1, Math.max(0, 1 - (sy - pad.t) / (canvas.height - pad.t - pad.b)));
      hbTestPoint = [nx, ny];
      drawHyperboxLab();
    });

    drawHyperboxLab();
    drawMembershipCurve();
  }

  // =========================================================================
  // 4. TRAIN VS TEST EVALUATION, RULE EXPLORER & STUDENT EXPLORER
  // =========================================================================
  function initEvaluationAndExplorers() {
    function renderEvalSplit() {
      const isTest = currentEvalSplit === "test";
      const m = isTest ? D.evaluation.test_cb : D.evaluation.train_cb;
      const hl = isTest ? D.evaluation.test_hl : D.evaluation.train_hl;

      document.getElementById("evalCardTitle").textContent = isTest
        ? `Bảng Chỉ số Đánh giá Cảnh báo trên Tập Test Độc lập (${fmtInt(m.total)} Mẫu)`
        : `Bảng Chỉ số Đánh giá Cảnh báo trên Toàn bộ Tập Train (${fmtInt(m.total)} Mẫu)`;

      document.getElementById("mF1").textContent = fmtPct(m.f1_macro);
      document.getElementById("mSens").textContent = fmtPct(m.sensitivity);
      document.getElementById("mSpec").textContent = fmtPct(m.specificity);
      document.getElementById("mPrec").textContent = fmtPct(m.precision_macro);
      document.getElementById("mRec").textContent = fmtPct(m.recall_macro);
      document.getElementById("mAcc").textContent = fmtPct(m.accuracy);

      document.getElementById("cmTP").textContent = fmtInt(m.tp);
      document.getElementById("cmFN").textContent = fmtInt(m.fn);
      document.getElementById("cmFP").textContent = fmtInt(m.fp);
      document.getElementById("cmTN").textContent = fmtInt(m.tn);

      document.getElementById("stage1PerfSummary").innerHTML = `<div>
        <strong>📊 Hiệu năng Đồng thời của Stage 1 (Phân loại 6 Mức Học lực trên tập ${isTest ? "Test" : "Train"}):</strong><br/>
        • Accuracy 6 lớp: <strong><code>${fmtPct(hl.accuracy)}</code></strong> &bull; F1-Score (Macro 6 lớp): <strong><code>${fmtPct(hl.f1_macro)}</code></strong><br/>
        • Độ nhạy chuyển tiếp nhóm <code>Học lực &le; 2 (Yếu/Kém)</code> sang Stage 2: <strong><code>${fmtPct(hl.low_group_sensitivity)}</code></strong> (Độ đặc hiệu: <code>${fmtPct(hl.low_group_specificity)}</code>).
      </div>`;
    }

    document.getElementById("evalSplitTest").addEventListener("click", (e) => {
      currentEvalSplit = "test";
      e.target.classList.add("active");
      document.getElementById("evalSplitTrain").classList.remove("active");
      renderEvalSplit();
    });
    document.getElementById("evalSplitTrain").addEventListener("click", (e) => {
      currentEvalSplit = "train";
      e.target.classList.add("active");
      document.getElementById("evalSplitTest").classList.remove("active");
      renderEvalSplit();
    });
    renderEvalSplit();

    // Train vs Test Bar Comparison Chart
    const p = themePalette();
    const tr = D.evaluation.train_cb, te = D.evaluation.test_cb;
    charts.trainVsTest = new Chart(document.getElementById("chartTrainVsTest"), {
      type: "bar",
      data: {
        labels: ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "Sensitivity", "Specificity"],
        datasets: [
          {
            label: "Tập Train (19,970 mẫu)",
            data: [tr.accuracy, tr.precision_macro, tr.recall_macro, tr.f1_macro, tr.sensitivity, tr.specificity],
            backgroundColor: "#2563eb",
            borderRadius: 5
          },
          {
            label: "Tập Test Độc lập (4,993 mẫu)",
            data: [te.accuracy, te.precision_macro, te.recall_macro, te.f1_macro, te.sensitivity, te.specificity],
            backgroundColor: "#059669",
            borderRadius: 5
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: p.text } } },
        scales: {
          x: { ticks: { color: p.text, font: { size: 11 } }, grid: { display: false } },
          y: { min: 92, max: 100.5, ticks: { color: p.text }, grid: { color: p.grid } }
        }
      }
    });

    // Hyperbox IF-THEN Rule Explorer
    const rStageEl = document.getElementById("ruleStageFilter");
    const rClassEl = document.getElementById("ruleClassFilter");
    const rSearchEl = document.getElementById("ruleSearchInput");
    const rListEl = document.getElementById("ruleListContainer");

    function populateRuleClassOptions() {
      const st = rStageEl.value;
      if (st === "canhbao") {
        rClassEl.innerHTML = `
          <option value="all">Tất cả nhãn Cảnh báo</option>
          <option value="1">🚨 Cảnh báo học tập (1)</option>
          <option value="0">✅ Bình thường (0)</option>
        `;
      } else {
        rClassEl.innerHTML = `<option value="all">Tất cả 6 mức Học lực</option>` +
          [6, 5, 4, 3, 2, 1].map((c) => `<option value="${c}">Mã ${c} - ${CLASS_NAMES[c]}</option>`).join("");
      }
    }

    function renderRules() {
      const st = rStageEl.value;
      const cls = rClassEl.value;
      const q = rSearchEl.value.trim().toLowerCase();
      let list = [...D.hyperboxes[st]].sort((a, b) => b.count - a.count);

      if (cls !== "all") list = list.filter((b) => b.label === Number(cls));
      if (q) list = list.filter((b) => `#${b.id}`.includes(q) || String(b.id) === q);

      const shown = list.slice(0, 45);
      rListEl.innerHTML = shown.map((b) => {
        const isWarn = st === "canhbao" ? b.label === 1 : b.label <= 2;
        const badgeHtml = st === "canhbao"
          ? (b.label === 1 ? `<span class="badge badge-danger">Cảnh báo (1)</span>` : `<span class="badge badge-safe">Bình thường (0)</span>`)
          : `<span class="badge hl-${b.label}">${CLASS_NAMES[b.label]} (${b.label})</span>`;

        return `
          <div class="rule-card ${isWarn ? "rule-danger" : "rule-safe"}">
            <div class="rule-header">
              <span>Hộp mờ <code class="mono">#${b.id}</code> &bull; Độ phủ: <strong>${b.count} mẫu</strong></span>
              ${badgeHtml}
            </div>
            <div class="rule-code">${formatBoxRule(b, st)}</div>
          </div>
        `;
      }).join("") || `<p style="color:var(--text-muted); text-align:center;">Không tìm thấy hộp mờ phù hợp.</p>`;
    }

    rStageEl.addEventListener("change", () => {
      populateRuleClassOptions();
      renderRules();
    });
    rClassEl.addEventListener("change", renderRules);
    rSearchEl.addEventListener("input", renderRules);
    populateRuleClassOptions();
    renderRules();

    // Student Record Explorer Table
    const recSplitEl = document.getElementById("recSplitFilter");
    const recStatEl = document.getElementById("recStatusFilter");
    const recSearchEl = document.getElementById("recSearchInput");
    const recBodyEl = document.getElementById("recordTableBody");

    function renderRecords() {
      const sp = recSplitEl.value;
      const st = recStatEl.value;
      const q = recSearchEl.value.trim().toLowerCase();

      let list = D.sample_records;
      if (sp !== "all") list = list.filter((r) => r.split === sp);
      if (st === "warning") list = list.filter((r) => r.cb_true === 1);
      else if (st === "normal_low") list = list.filter((r) => r.hl_true <= 2 && r.cb_true === 0);
      else if (st === "mismatch") list = list.filter((r) => r.cb_true !== r.cb_pred);

      if (q) {
        list = list.filter((r) =>
          r.nganh.toLowerCase().includes(q) ||
          r.khoa.toLowerCase().includes(q) ||
          String(r.stt).includes(q)
        );
      }

      const shown = list.slice(0, 70);
      recBodyEl.innerHTML = shown.map((r, idx) => {
        const match = r.cb_true === r.cb_pred;
        const trueBadge = r.cb_true === 1
          ? `<span class="badge badge-danger">CB</span>`
          : `<span class="badge badge-safe">BT</span>`;
        const predBadge = r.cb_pred === 1
          ? `<span class="badge badge-danger">CB</span>`
          : `<span class="badge badge-safe">BT</span>`;

        return `
          <tr>
            <td class="mono">#${r.stt}<br/><span style="font-size:10.5px; color:var(--text-muted);">${r.split.toUpperCase()}</span></td>
            <td><strong>${r.nganh}</strong><br/><span style="font-size:11.5px; color:var(--text-muted);">${r.khoa} &bull; HL: ${CLASS_NAMES[r.hl_true]}</span></td>
            <td class="text-right mono">${r.ky}</td>
            <td class="text-right mono"><strong>${r.tbc_hk.toFixed(2)}</strong></td>
            <td class="text-right mono">${r.tbc_tl.toFixed(2)}</td>
            <td class="text-right mono">${r.tc_dat} / <span style="color:${r.tc_f > 0 ? "var(--danger-color)" : "inherit"}">${r.tc_f}F</span></td>
            <td style="white-space:nowrap;">${trueBadge} &rarr; ${predBadge} ${match ? "✅" : "⚠️"}</td>
            <td><button type="button" class="btn-mini load-sim-btn" data-idx="${idx}">Nạp AI</button></td>
          </tr>
        `;
      }).join("") || `<tr><td colspan="8" class="text-center">Không có bản ghi phù hợp bộ lọc.</td></tr>`;

      recBodyEl.querySelectorAll(".load-sim-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const rec = shown[Number(btn.dataset.idx)];
          loadRecordIntoSimulator(rec);
        });
      });
    }

    [recSplitEl, recStatEl].forEach((el) => el.addEventListener("change", renderRecords));
    recSearchEl.addEventListener("input", renderRecords);
    renderRecords();
  }

  // =========================================================================
  // 7. EXACT LIVE CASCADE FMNN INFERENCE + HAUI REGULATION ADVISOR
  // =========================================================================
  function scaleFeatures(raw5) {
    const xMin = D.model_config.x_min;
    const xMax = D.model_config.x_max;
    return raw5.map((v, i) => {
      const s = (v - xMin[i]) / (xMax[i] - xMin[i] + 1e-12);
      return Math.min(1.0, Math.max(0.0, s));
    });
  }

  function calcFullMembership(xNorm, box, gamma) {
    const n = xNorm.length;
    let sum = 0.0;
    for (let i = 0; i < n; i++) {
      const u = Math.min(1.0, Math.max(0.0, gamma * (xNorm[i] - box.w[i])));
      const l = Math.min(1.0, Math.max(0.0, gamma * (box.v[i] - xNorm[i])));
      sum += (1.0 - u) + (1.0 - l);
    }
    return sum / (2.0 * n);
  }

  function calcCenterDist(xNorm, box) {
    let s = 0.0;
    for (let i = 0; i < xNorm.length; i++) {
      const c = (box.v[i] + box.w[i]) / 2.0;
      const d = c - xNorm[i];
      s += d * d;
    }
    return Math.sqrt(s);
  }

  function inferFMNNBoxes(xNorm, boxes, gamma) {
    const eps = 1e-7;
    let maxMem = -1.0;
    const scored = boxes.map((box) => {
      const mem = calcFullMembership(xNorm, box, gamma);
      const dist = calcCenterDist(xNorm, box);
      if (mem > maxMem) maxMem = mem;
      return { box, mem, dist };
    });

    const candidates = scored.filter((item) => Math.abs(item.mem - maxMem) <= eps);
    let winner = candidates[0];
    if (candidates.length > 1) {
      for (const c of candidates) {
        if (c.dist < winner.dist) winner = c;
      }
    }

    scored.sort((a, b) => (Math.abs(b.mem - a.mem) > eps ? b.mem - a.mem : a.dist - b.dist));
    return {
      predLabel: winner.box.label,
      winner,
      top3: scored.slice(0, 3)
    };
  }

  const PRESETS = {
    sem1_risk: { tbcHk: 0.72, tbcTl: 0.72, tcDat: 9, tcF: 6, kyXet: 1, klct: 135, retakeTc: 6, prevWarn: 0 },
    year2_f: { tbcHk: 0.92, tbcTl: 1.35, tcDat: 42, tcF: 6, kyXet: 3, klct: 135, retakeTc: 9, prevWarn: 1 },
    fuzzy_border: { tbcHk: 1.08, tbcTl: 1.36, tcDat: 46, tcF: 4, kyXet: 4, klct: 135, retakeTc: 4, prevWarn: 0 },
    deferred: { tbcHk: 0.00, tbcTl: 2.48, tcDat: 58, tcF: 0, kyXet: 4, klct: 135, retakeTc: 0, prevWarn: 0 },
    degree_drop: { tbcHk: 3.35, tbcTl: 3.28, tcDat: 112, tcF: 0, kyXet: 6, klct: 135, retakeTc: 8, prevWarn: 0 },
    safe: { tbcHk: 3.68, tbcTl: 3.56, tcDat: 84, tcF: 0, kyXet: 5, klct: 135, retakeTc: 0, prevWarn: 0 }
  };

  function syncSliderPair(numId, sliderId, onChange) {
    const numEl = document.getElementById(numId);
    const sldEl = document.getElementById(sliderId);
    sldEl.addEventListener("input", () => {
      numEl.value = sldEl.value;
      onChange();
    });
    numEl.addEventListener("input", () => {
      sldEl.value = numEl.value;
      onChange();
    });
  }

  function setSimValues(vals) {
    const pairs = [
      ["inTbcHk", "inTbcHkSlider", vals.tbcHk],
      ["inTbcTl", "inTbcTlSlider", vals.tbcTl],
      ["inTcDat", "inTcDatSlider", vals.tcDat],
      ["inTcF", "inTcFSlider", vals.tcF],
      ["inKyXet", "inKyXetSlider", vals.kyXet]
    ];
    pairs.forEach(([nId, sId, v]) => {
      document.getElementById(nId).value = v;
      document.getElementById(sId).value = v;
    });
    if (vals.klct !== undefined) document.getElementById("inKlct").value = vals.klct;
    if (vals.retakeTc !== undefined) document.getElementById("inRetakeTc").value = vals.retakeTc;
    if (vals.prevWarn !== undefined) document.getElementById("inPrevWarn").value = String(vals.prevWarn);
    runLivePrediction();
  }

  function loadRecordIntoSimulator(rec) {
    document.querySelectorAll(".preset-chip").forEach((c) => c.classList.remove("active"));
    setSimValues({
      tbcHk: rec.tbc_hk,
      tbcTl: rec.tbc_tl,
      tcDat: rec.tc_dat,
      tcF: rec.tc_f,
      kyXet: rec.ky,
      klct: 135,
      retakeTc: rec.tc_f,
      prevWarn: 0
    });
    document.getElementById("du-bao").scrollIntoView({ behavior: "smooth" });
  }

  function runLivePrediction() {
    const tbcHk = Math.min(4, Math.max(0, parseFloat(document.getElementById("inTbcHk").value) || 0));
    const tbcTl = Math.min(4, Math.max(0, parseFloat(document.getElementById("inTbcTl").value) || 0));
    const tcDat = Math.max(0, parseInt(document.getElementById("inTcDat").value, 10) || 0);
    const tcF = Math.max(0, parseInt(document.getElementById("inTcF").value, 10) || 0);
    const kyXet = Math.max(1, parseInt(document.getElementById("inKyXet").value, 10) || 1);
    const klct = Math.max(100, parseInt(document.getElementById("inKlct").value, 10) || 135);
    const retakeTc = Math.max(tcF, parseInt(document.getElementById("inRetakeTc").value, 10) || 0);
    const prevWarn = parseInt(document.getElementById("inPrevWarn").value, 10) || 0;
    const useFallback = document.getElementById("inUseFallback").checked;

    const xNorm = scaleFeatures([tbcHk, tbcTl, tcDat, tcF, kyXet]);

    // Stage 1: Học lực
    const s1 = inferFMNNBoxes(xNorm, D.hyperboxes.hocluc, D.model_config.gamma_hl);
    const predHl = s1.predLabel;

    // Stage 2: Cảnh báo
    const s2 = inferFMNNBoxes(xNorm, D.hyperboxes.canhbao, D.model_config.gamma_cb);
    const stage2Activated = predHl <= 2;
    const isWarningFmnn = stage2Activated ? s2.predLabel : 0;

    // Fallback Rules (exact match to AcademicWarningPipeline.predict_student)
    const isDeferredLeave = (tbcHk === 0.0 && tcF === 0 && tcDat > 0);
    let ruleWarning = false;
    const fallbackReasons = [];
    if (useFallback && !isDeferredLeave) {
      if (kyXet === 1 && (tbcHk < 0.80 || tcF >= 9)) {
        ruleWarning = true;
        fallbackReasons.push(tbcHk < 0.80 ? "Học kỳ 1 có TBC HK < 0.80" : "Học kỳ 1 có Số TC F >= 9");
      }
      if (kyXet > 1 && tbcHk < 1.00 && tcF > 0) {
        ruleWarning = true;
        fallbackReasons.push("Học kỳ >= 2 có TBC HK < 1.00 kèm phát sinh tín chỉ F");
      }
      if (kyXet > 1 && tbcHk > 0.0 && tbcHk < 0.80) {
        ruleWarning = true;
        fallbackReasons.push("Học kỳ >= 2 có TBC HK sụt giảm sâu < 0.80");
      }
    }
    const finalWarning = (isWarningFmnn === 1 || ruleWarning) ? 1 : 0;

    // HaUI Regulation Checks (Điều 10, 11, 13, 14)
    const creditRatio = tcDat / klct;
    let yearLevel = "Trình độ Năm thứ nhất";
    let tlThreshold = 1.20;
    if (creditRatio > 0.75) {
      yearLevel = "Trình độ Năm cuối khóa (> 3/4 KLCT)";
      tlThreshold = 1.80;
    } else if (creditRatio > 0.50) {
      yearLevel = "Trình độ Năm thứ ba (1/2 – 3/4 KLCT)";
      tlThreshold = 1.60;
    } else if (creditRatio > 0.25) {
      yearLevel = "Trình độ Năm thứ hai (1/4 – 1/2 KLCT)";
      tlThreshold = 1.40;
    } else {
      yearLevel = "Trình độ Năm thứ nhất (≤ 1/4 KLCT)";
      tlThreshold = 1.20;
    }

    const hkThreshold = kyXet === 1 ? 0.80 : 1.00;
    const violate11a = !isDeferredLeave && (tbcHk < hkThreshold);
    const violate11b = !isDeferredLeave && (tbcTl < tlThreshold);
    const dismissalRisk = (finalWarning === 1 || violate11a || violate11b) && prevWarn === 1;
    const retakePct = (retakeTc / klct) * 100.0;
    const degreeDowngradeRisk = retakePct > 5.0;

    // 1. Render Main Verdict Banner
    const banner = document.getElementById("predBanner");
    if (dismissalRisk) {
      banner.className = "result-banner status-warning";
      banner.innerHTML = `
        <div>
          <span class="badge badge-danger">🚨 BÁO ĐỘNG ĐỎ — ĐIỀU 11 KHOẢN 2a</span>
          <div class="result-verdict-title" style="color:var(--danger-color);">CẢNH BÁO HỌC TẬP LẦN 2 LIÊN TIẾP &rarr; NGUY CƠ BUỘC THÔI HỌC!</div>
          <div style="font-size:13.5px; color:var(--text-secondary);">Mô hình Cascade FMNN dự đoán <strong>Cảnh báo (1)</strong> kết hợp tiền sử cảnh báo kỳ trước. Cần can thiệp học vụ khẩn cấp!</div>
        </div>
        <div class="text-right">
          <span class="badge hl-${predHl}" style="font-size:13.5px; padding:6px 12px;">Học lực AI: ${CLASS_NAMES[predHl]} (${predHl})</span>
        </div>`;
    } else if (finalWarning === 1) {
      banner.className = "result-banner status-warning";
      banner.innerHTML = `
        <div>
          <span class="badge badge-danger">⚠️ KẾT LUẬN MÔ HÌNH CASCADE FMNN: CẢNH BÁO = 1</span>
          <div class="result-verdict-title" style="color:var(--danger-color);">THUỘC DIỆN CẢNH BÁO KẾT QUẢ HỌC TẬP</div>
          <div style="font-size:13.5px; color:var(--text-secondary);">Độ khớp hộp mờ Cảnh báo đạt <strong>${(s2.winner.mem * 100).toFixed(2)}%</strong> ${ruleWarning ? "+ Kích hoạt Luật dự phòng Quy chế" : "(Phát hiện bởi Mạng Nơ-ron Mờ Stage 2)"}.</div>
        </div>
        <div class="text-right">
          <span class="badge hl-${predHl}" style="font-size:13.5px; padding:6px 12px;">Học lực AI: ${CLASS_NAMES[predHl]} (${predHl})</span>
        </div>`;
    } else if (isDeferredLeave) {
      banner.className = "result-banner status-caution";
      banner.innerHTML = `
        <div>
          <span class="badge badge-warn">⏸️ NHẬN DIỆN NGHIỆP VỤ ĐIỀU 14</span>
          <div class="result-verdict-title" style="color:var(--warn-color);">NGHỈ HỌC TẠM THỜI / BẢO LƯU KẾT QUẢ (KHÔNG CẢNH BÁO)</div>
          <div style="font-size:13.5px; color:var(--text-secondary);">Sinh viên có <code>TBC HK = 0.00, Số TC F = 0, Số TC Đạt = ${tcDat} &gt; 0</code> &rarr; Hệ thống bảo vệ không phát cảnh báo giả.</div>
        </div>
        <div class="text-right">
          <span class="badge badge-safe" style="font-size:13.5px; padding:6px 12px;">Cảnh báo AI: Bình thường (0)</span>
        </div>`;
    } else if (violate11b || predHl <= 2 || degreeDowngradeRisk) {
      banner.className = "result-banner status-caution";
      banner.innerHTML = `
        <div>
          <span class="badge badge-warn">🔍 THEO DÕI SỚM / LƯU Ý QUY CHẾ</span>
          <div class="result-verdict-title" style="color:var(--warn-color);">CHƯA BỊ CẢNH BÁO AI NHƯNG CÓ CHỈ SỐ CẦN LƯU Ý</div>
          <div style="font-size:13.5px; color:var(--text-secondary);">${violate11b ? `Điểm TBC TL (${tbcTl.toFixed(2)}) thấp hơn ngưỡng ${tlThreshold.toFixed(2)} của ${yearLevel}. ` : ""}${degreeDowngradeRisk && tbcTl >= 3.2 ? "Tổng tín chỉ học lại vượt 5% KLCT (nguy cơ hạ hạng bằng Giỏi/Xuất sắc)." : "Nên chủ động cải thiện điểm ở học kỳ tới."}</div>
        </div>
        <div class="text-right">
          <span class="badge hl-${predHl}" style="font-size:13.5px; padding:6px 12px;">Học lực AI: ${CLASS_NAMES[predHl]} (${predHl})</span>
        </div>`;
    } else {
      banner.className = "result-banner status-safe";
      banner.innerHTML = `
        <div>
          <span class="badge badge-safe">✅ KẾT LUẬN MÔ HÌNH CASCADE FMNN: BÌNH THƯỜNG = 0</span>
          <div class="result-verdict-title" style="color:var(--safe-color);">TRẠNG THÁI HỌC TẬP AN TOÀN &amp; ĐÚNG TIẾN ĐỘ</div>
          <div style="font-size:13.5px; color:var(--text-secondary);">Độ khớp siêu hộp mờ Học lực <strong>${CLASS_NAMES[predHl]}</strong> đạt <strong>${(s1.winner.mem * 100).toFixed(2)}%</strong>. Đáp ứng toàn bộ ngưỡng Điều 11 Quy chế ĐHCNHN.</div>
        </div>
        <div class="text-right">
          <span class="badge hl-${predHl}" style="font-size:13.5px; padding:6px 12px;">Học lực AI: ${CLASS_NAMES[predHl]} (${predHl})</span>
        </div>`;
    }

    // 2. Render Stage 1 Details
    document.getElementById("predStage1Box").innerHTML = `
      <div style="margin-bottom:10px; font-size:13.5px;">
        Dự đoán: <span class="badge hl-${predHl}">Mã ${predHl} — ${CLASS_NAMES[predHl]}</span>
        &bull; Hộp thắng: <code class="mono">#${s1.winner.box.id}</code> (N=${s1.winner.box.count})
      </div>
      ${s1.top3.map((item) => `
        <div style="margin-bottom:8px; font-size:12.5px;">
          <div style="display:flex; justify-content:space-between;">
            <span>Hộp <code class="mono">#${item.box.id}</code> (${CLASS_NAMES[item.box.label]})</span>
            <strong class="mono">${(item.mem * 100).toFixed(2)}%</strong>
          </div>
          <div class="membership-bar-track">
            <div class="membership-bar-fill ${item.box.label <= 2 ? "danger" : ""}" style="width:${(item.mem * 100).toFixed(1)}%"></div>
          </div>
        </div>
      `).join("")}
      <div class="rule-code" style="font-size:11.8px; margin-top:8px; padding-top:8px; border-top:1px solid var(--border-color);">
        ${formatBoxRule(s1.winner.box, "hocluc")}
      </div>
    `;

    // 3. Render Stage 2 & Fallback Details
    if (!stage2Activated) {
      document.getElementById("predStage2Box").innerHTML = `
        <div class="callout callout-safe" style="margin-bottom:10px;">
          <div>
            <strong>Cổng Liên hoàn Stage 1 &rarr; Stage 2: ĐÓNG</strong><br/>
            Vì Học lực dự đoán là <strong>${CLASS_NAMES[predHl]} (Mã ${predHl} &gt; 2)</strong>, mô hình kết luận ngay <code>is_warning_fmnn = 0</code> giúp triệt tiêu báo động giả cho sinh viên khá giỏi!
          </div>
        </div>
        <div style="font-size:12.5px; color:var(--text-muted);">
          • Luật dự phòng cứng (Fallback): <strong>${ruleWarning ? "Kích hoạt (1)" : "Không vi phạm (0)"}</strong><br/>
          • Hộp Stage 2 gần nhất (tham khảo): <code class="mono">#${s2.winner.box.id}</code> (${s2.winner.box.label === 1 ? "Cảnh báo" : "Bình thường"} — độ thuộc ${(s2.winner.mem * 100).toFixed(2)}%).
        </div>
      `;
    } else {
      document.getElementById("predStage2Box").innerHTML = `
        <div style="margin-bottom:10px; font-size:13.5px;">
          Cổng <code>Học lực &le; 2</code>: <span class="badge badge-warn">ĐÃ KÍCH HOẠT</span> &rarr;
          FMNN: <span class="badge ${isWarningFmnn ? "badge-danger" : "badge-safe"}">${isWarningFmnn ? "Cảnh báo (1)" : "Bình thường (0)"}</span>
        </div>
        ${s2.top3.map((item) => `
          <div style="margin-bottom:8px; font-size:12.5px;">
            <div style="display:flex; justify-content:space-between;">
              <span>Hộp <code class="mono">#${item.box.id}</code> (${item.box.label === 1 ? "Cảnh báo" : "Bình thường"})</span>
              <strong class="mono">${(item.mem * 100).toFixed(2)}%</strong>
            </div>
            <div class="membership-bar-track">
              <div class="membership-bar-fill ${item.box.label === 1 ? "danger" : ""}" style="width:${(item.mem * 100).toFixed(1)}%"></div>
            </div>
          </div>
        `).join("")}
        <div style="font-size:12px; margin-top:6px;">
          • Luật dự phòng (Fallback): <strong>${ruleWarning ? `Kích hoạt (${fallbackReasons.join("; ")})` : "Không kích hoạt"}</strong>
        </div>
        <div class="rule-code" style="font-size:11.8px; margin-top:8px; padding-top:8px; border-top:1px solid var(--border-color);">
          ${formatBoxRule(s2.winner.box, "canhbao")}
        </div>
      `;
    }

    // 4. HaUI Regulation Checklist
    const checks = [
      {
        icon: "📐",
        html: `<div><strong>Xếp trình độ năm học (Điều 10 Khoản 5):</strong> Tích lũy <code>${tcDat} / ${klct} TC</code> (<code>${(creditRatio * 100).toFixed(1)}%</code>) &rArr; <strong>${yearLevel}</strong>.</div>`
      },
      {
        icon: isDeferredLeave ? "⏸️" : (violate11a ? "❌" : "✅"),
        html: isDeferredLeave
          ? `<div><strong>Điều 14 (Nghỉ học tạm thời / Bảo lưu):</strong> <code>TBC HK = 0.00</code> và không phát sinh tín chỉ F &rArr; Ghi nhận trạng thái tạm dừng hợp lệ, miễn xét ngưỡng Điều 11 K1a.</div>`
          : `<div><strong>Điều 11 Khoản 1a (Ngưỡng Điểm TBC Học kỳ):</strong> Kỳ ${kyXet} yêu cầu <code>TBC HK &ge; ${hkThreshold.toFixed(2)}</code>. Hiện tại đạt <strong><code>${tbcHk.toFixed(2)}</code></strong> &rArr; <strong style="color:${violate11a ? "var(--danger-color)" : "var(--safe-color)"}">${violate11a ? "VI PHẠM NGƯỠNG CẢNH BÁO HỌC KỲ" : "Đạt yêu cầu"}</strong>.</div>`
      },
      {
        icon: isDeferredLeave ? "⏸️" : (violate11b ? "❌" : "✅"),
        html: `<div><strong>Điều 11 Khoản 1b (Ngưỡng Điểm TBC Tích lũy):</strong> ${yearLevel} yêu cầu <code>TBC TL &ge; ${tlThreshold.toFixed(2)}</code>. Hiện tại đạt <strong><code>${tbcTl.toFixed(2)}</code></strong> &rArr; <strong style="color:${violate11b ? "var(--danger-color)" : "var(--safe-color)"}">${violate11b ? "VI PHẠM NGƯỠNG TÍCH LŨY NĂM HỌC" : "Đạt yêu cầu"}</strong>.</div>`
      },
      {
        icon: dismissalRisk ? "🚨" : "🛡️",
        html: `<div><strong>Điều 11 Khoản 2a (Kiểm tra Buộc thôi học liên tiếp):</strong> ${dismissalRisk
          ? `<strong style="color:var(--danger-color)">NGUY HIỂM! Đây là lần thứ 2 liên tiếp rơi vào diện cảnh báo học tập &rarr; Thuộc diện xét Buộc thôi học!</strong>`
          : (finalWarning === 1 ? "Cảnh báo lần 1 — Tuyệt đối không được để bị cảnh báo thêm ở học kỳ chính kế tiếp!" : "An toàn (Không bị cảnh báo 2 học kỳ liên tiếp).")}</div>`
      },
      {
        icon: degreeDowngradeRisk ? "⚠️" : "🎓",
        html: `<div><strong>Điều 13 Khoản 1d &amp; 4a (Tốt nghiệp &amp; Ngưỡng 5% Học lại):</strong> Chuẩn TN yêu cầu <code>TBC TL &ge; 2.00</code> (Hiện tại: <code>${tbcTl.toFixed(2)}</code>). Tổng TC học lại = <code>${retakeTc} TC (${retakePct.toFixed(2)}% KLCT)</code> ${degreeDowngradeRisk
          ? `&rarr; <strong style="color:var(--warn-color)">Vượt trần 5% (${(klct * 0.05).toFixed(1)} TC): Sẽ bị giảm 1 mức nếu tốt nghiệp loại Giỏi / Xuất sắc!</strong>`
          : `&rarr; Nằm trong giới hạn an toàn &le; 5% (còn dư tối đa ${Math.max(0, Math.floor(klct * 0.05) - retakeTc)} TC trước khi chạm trần hạ bằng).`}</div>`
      }
    ];
    document.getElementById("predRegChecklist").innerHTML = checks
      .map((c) => `<li class="reg-check-item"><span class="reg-icon">${c.icon}</span>${c.html}</li>`)
      .join("");

    // 5. Personalized Action Plan & Next-Semester Target GPA Calculation
    const recCredits = finalWarning === 1 ? 14 : 18;
    const targetCum = Math.max(tlThreshold + 0.05, 2.00);
    const neededPts = targetCum * (tcDat + recCredits) - tbcTl * tcDat;
    const reqNextHkGpa = Math.max(1.00, neededPts / recCredits);

    let planHtml = `<ul style="margin:0; padding-left:18px; font-size:13.5px; display:flex; flex-direction:column; gap:7px;">`;
    if (finalWarning === 1 || violate11a || violate11b) {
      planHtml += `<li><strong>1. Tận dụng ngay Học kỳ phụ (Điều 6 K2 &amp; Điều 10 K1c):</strong> Đăng ký học lại ngay <strong>${Math.max(tcF, 3)} TC</strong> bị điểm F/D ở học kỳ phụ sắp tới vì điểm học kỳ phụ được <strong>gộp trực tiếp vào học kỳ chính liền trước</strong> để nâng TBC HK và TBC TL!</li>`;
      planHtml += `<li><strong>2. Định mức đăng ký Học kỳ chính kế tiếp (Điều 7 K5):</strong> Không đăng ký dàn trải quá sức; chỉ nên đăng ký <strong>12 – ${recCredits} tín chỉ</strong> (vẫn đảm bảo mức tối thiểu &ge; 10 TC) và rút học phần trước tuần thứ 08 nếu có môn quá tải.</li>`;
      if (reqNextHkGpa <= 4.0) {
        planHtml += `<li><strong>3. Điểm mục tiêu định lượng kỳ tới:</strong> Với khối lượng dự kiến <code>${recCredits} TC</code> mới, sinh viên cần đạt tối thiểu <strong><code>TBC HK &ge; ${reqNextHkGpa.toFixed(2)} / 4.00</code></strong> ở kỳ kế tiếp để kéo <code>TBC TL</code> lên mức an toàn <code>${targetCum.toFixed(2)}</code>.</li>`;
      } else {
        planHtml += `<li><strong>3. Lộ trình phục hồi 2 học kỳ:</strong> Do khối lượng tích lũy đã lớn, cần ưu tiên <strong>học cải thiện / thay thế điểm F và D</strong> (Điều 9 K8b lấy điểm cao nhất) và giữ <code>TBC HK &ge; 2.20</code> ở kỳ tới để thoát hoàn toàn khỏi ngưỡng Điều 11 Khoản 1a (<code>&ge; 1.00</code>).</li>`;
      }
      planHtml += `<li><strong>4. Kỷ luật chuyên cần (Điều 8 K6e &amp; Điều 9 K4):</strong> Kiểm soát vắng mặt <strong>&le; 30% số giờ</strong> và tuyệt đối tránh điểm 0 thi cuối kỳ (điểm liệt). Nếu đã có chứng chỉ <strong>IELTS 4.5+ / TOEIC 405+ / MOS / IC3</strong>, nộp hồ sơ xét miễn điểm <code>R</code> theo <strong>QĐ 1633/2025</strong> trước 04 tuần để giảm tải môn học.</li>`;
    } else {
      const nextTargetTier = tbcTl < 2.5 ? { name: "Khá (2.50)", g: 2.50 } : (tbcTl < 3.2 ? { name: "Giỏi (3.20)", g: 3.20 } : { name: "Xuất sắc (3.60)", g: 3.60 });
      const reqForTier = (nextTargetTier.g * (tcDat + 18) - tbcTl * tcDat) / 18;
      planHtml += `<li><strong>1. Duy trì phong độ &amp; Tối ưu lộ trình tín chỉ:</strong> Có thể đăng ký <strong>18 – 22 tín chỉ/kỳ</strong> (tối đa 27 TC theo Điều 7 K5b) hoặc đăng ký học vượt ở học kỳ phụ để rút ngắn thời gian tốt nghiệp.</li>`;
      if (tbcTl < 3.60) {
        planHtml += `<li><strong>2. Mục tiêu nâng hạng Học lực lên ${nextTargetTier.name}:</strong> Nếu kỳ tới đăng ký <code>18 TC</code>, điểm trung bình học kỳ cần đạt khoảng <strong><code>${Math.min(4.0, Math.max(2.0, reqForTier)).toFixed(2)} / 4.00</code></strong>${reqForTier > 4.0 ? " (kết hợp học cải thiện các môn điểm D/D+ ở HK phụ)" : ""}.</li>`;
      }
      planHtml += `<li><strong>3. Tận dụng Quy định Công nhận Tín chỉ mới (QĐ 1633/QĐ-ĐHCN 2025):</strong> Xét miễn sớm các học phần Ngoại ngữ / Kỹ năng CNTT bằng chứng chỉ quốc tế hoặc tham gia <strong>Nghiên cứu khoa học / Olympic</strong> (đạt từ giải Ba cấp Trường được quy đổi <strong>7.0 – 10.0 điểm</strong> cho 01 học phần tương đương).</li>`;
    }
    planHtml += `</ul>`;
    document.getElementById("predActionPlan").innerHTML = planHtml;
  }

  function initSimulator() {
    syncSliderPair("inTbcHk", "inTbcHkSlider", runLivePrediction);
    syncSliderPair("inTbcTl", "inTbcTlSlider", runLivePrediction);
    syncSliderPair("inTcDat", "inTcDatSlider", runLivePrediction);
    syncSliderPair("inTcF", "inTcFSlider", runLivePrediction);
    syncSliderPair("inKyXet", "inKyXetSlider", runLivePrediction);

    ["inKlct", "inRetakeTc", "inPrevWarn", "inUseFallback"].forEach((id) => {
      document.getElementById(id).addEventListener("input", runLivePrediction);
      document.getElementById(id).addEventListener("change", runLivePrediction);
    });

    const chips = document.querySelectorAll(".preset-chip");
    chips.forEach((chip) => {
      chip.addEventListener("click", () => {
        chips.forEach((c) => c.classList.toggle("active", c === chip));
        const p = PRESETS[chip.dataset.preset];
        if (p) setSimValues(p);
      });
    });

    setSimValues(PRESETS.sem1_risk);
  }

  // =========================================================================
  // THEME REFRESH FOR CHART.JS INSTANCES
  // =========================================================================
  function refreshAllChartsTheme() {
    const p = themePalette();
    Object.values(charts).forEach((ch) => {
      if (!ch) return;
      if (ch.options.plugins?.legend?.labels) {
        ch.options.plugins.legend.labels.color = p.text;
      }
      Object.values(ch.options.scales || {}).forEach((sc) => {
        if (sc.ticks) sc.ticks.color = p.text;
        if (sc.title) sc.title.color = p.text;
        if (sc.grid && sc.grid.display !== false && sc.grid.drawOnChartArea !== false) {
          sc.grid.color = p.grid;
        }
      });
      ch.update("none");
    });
  }

  // =========================================================================
  // BOOTSTRAP
  // =========================================================================
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initScrollSpy();
    initHeroAndStepper();
    initRegulationModule();
    initHyperboxLab();
    initEvaluationAndExplorers();
    initSimulator();
  });
})();
