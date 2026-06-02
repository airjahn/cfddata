#!/usr/bin/env python3
"""
Record complete software testing GIF for NACA4412 at AoA=4.0, Re=3e6, Ma=0.5.
Covers: CFD Simulation → Physical Model (PGNNfoil Rollout) → Real Data → Data Assimilation.
"""
from playwright.sync_api import sync_playwright
import os, base64, time
from PIL import Image
import io

OUT = "/home/air/cfddata/results/thesis_figures/screenshots"
os.makedirs(OUT, exist_ok=True)
BASE = "http://localhost:8000"

frames = []


def cdp_frame(page, label=""):
    client = page.context.new_cdp_session(page)
    result = client.send("Page.captureScreenshot", {
        "format": "png", "captureBeyondViewport": False
    })
    client.detach()
    img = Image.open(io.BytesIO(base64.b64decode(result["data"])))
    frames.append(img)
    print(f"  [{len(frames)-1:02d}] {label}")
    return img


def wait_for_da_result(page, timeout=90):
    start = time.time()
    while time.time() - start < timeout:
        status = page.locator("#da-statusBar").text_content() or ""
        if "RMSE" in status or "Error" in status or "完成" in status or "改进" in status:
            return True
        try:
            if page.locator("#da-resultsSection.visible").count() > 0:
                return True
        except:
            pass
        page.wait_for_timeout(2000)
    return False


with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=False,
        args=['--font-render-hinting=none']
    )
    context = browser.new_context(
        viewport={"width": 1400, "height": 900},
        device_scale_factor=2,
    )
    page = context.new_page()
    page.set_default_timeout(30000)

    # ================================================================
    # MODULE 1: CFD Simulation
    # ================================================================
    print("\n=== MODULE 1: CFD Simulation ===")

    page.goto(BASE)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2000)

    # 1a. Parameter setup
    page.select_option("#sim-airfoil", "naca4412")
    page.fill("#sim-aoa", "4.0")
    page.fill("#sim-re", "3000000")
    page.fill("#sim-ma", "0.5")
    page.wait_for_timeout(800)
    cdp_frame(page, "CFD: parameter setup")

    # 1b. Browse Results
    page.locator(".sub-tab").nth(1).click()
    page.wait_for_timeout(1500)
    page.select_option("#browse-airfoil", "naca4412")
    page.wait_for_timeout(2000)

    # Click AoA=4.0 condition
    cond_cards = page.locator(".condition-item-card")
    for i in range(cond_cards.count()):
        text = cond_cards.nth(i).text_content() or ""
        if "4.0°" in text and "3.86" not in text:
            cond_cards.nth(i).click()
            break
    else:
        if cond_cards.count() > 4:
            cond_cards.nth(4).click()
    page.wait_for_timeout(3000)
    cdp_frame(page, "CFD: Cp distribution (AoA=4.0°)")

    # 1c. Pressure field tab
    try:
        tabs = page.locator("#browse-resultsSection .tab-btn, #browse-resultsSection .tab, #browse-resultsSection button")
        for i in range(tabs.count()):
            txt = tabs.nth(i).text_content() or ""
            if "压力" in txt or "场" in txt:
                tabs.nth(i).click()
                page.wait_for_timeout(2000)
                break
    except:
        pass
    cdp_frame(page, "CFD: pressure field")

    # 1d. Show export link (scroll down to CSV download)
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.wait_for_timeout(800)
    cdp_frame(page, "CFD: export data (CSV download)")

    # ================================================================
    # MODULE 2: Physical Model — PGNNfoil Rollout
    # ================================================================
    print("\n=== MODULE 2: Physical Model (PGNNfoil Rollout) ===")

    page.locator(".main-nav button").nth(2).click()
    page.wait_for_timeout(1500)

    # Select PGNNfoil
    page.select_option("#model-airfoil", "naca0012")
    page.select_option("#model-type", "pgnnfoil")
    page.wait_for_timeout(800)

    # Select rollout mode, amp=4°
    page.select_option("#pgnn-amplitude", "2")
    page.wait_for_timeout(300)
    page.select_option("#pgnn-mode", "rollout")
    page.wait_for_timeout(500)
    page.fill("#pgnn-steps", "29")
    page.wait_for_timeout(500)
    cdp_frame(page, "PGNNfoil: rollout parameter setup")

    # Run
    page.locator("#model-runBtn").click()
    page.wait_for_timeout(2500)
    cdp_frame(page, "PGNNfoil: running rollout...")

    # Wait for completion
    start = time.time()
    while time.time() - start < 60:
        status = page.locator("#model-statusBar").text_content() or ""
        if "MSE" in status or "Error" in status:
            break
        try:
            if page.locator("#model-resultsSection.visible").count() > 0:
                break
        except:
            pass
        page.wait_for_timeout(1500)

    page.wait_for_timeout(3000)
    page.evaluate("window.scrollTo(0, 80)")
    page.wait_for_timeout(500)

    # Capture multiple frames of the animation
    cdp_frame(page, "PGNNfoil rollout: result + animation (t=0)")
    for i in range(5):
        page.wait_for_timeout(500)
        cdp_frame(page, f"PGNNfoil rollout: animation (t={i+1})")

    # Show export
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.wait_for_timeout(600)
    cdp_frame(page, "PGNNfoil: export data (CSV download)")

    # ================================================================
    # MODULE 3: Real Data
    # ================================================================
    print("\n=== MODULE 3: Real Data ===")

    page.locator(".main-nav button").nth(1).click()
    page.wait_for_timeout(1500)

    # Experimental data
    try:
        page.select_option("#real-airfoil", "naca4412")
        page.wait_for_timeout(1500)
        case_sel = page.locator("#real-case")
        options = case_sel.locator("option").all()
        if len(options) > 1:
            case_sel.select_option(index=1)
            page.wait_for_timeout(2000)
    except:
        pass
    cdp_frame(page, "Real Data: experimental Cp")

    # Upload observations
    page.locator("#page-realdata .sub-nav button").nth(1).click()
    page.wait_for_timeout(800)
    try:
        page.select_option("#obs-upload-airfoil", "naca4412")
        page.fill("#obs-paste-data", "0.05,-0.82\n0.10,-1.21\n0.15,-1.05\n0.20,-0.93\n0.30,-0.72\n0.50,-0.38\n0.70,-0.12\n0.90,0.04")
    except:
        pass
    page.wait_for_timeout(500)
    cdp_frame(page, "Real Data: upload observations")

    # Real-time monitor
    page.locator("#page-realdata .sub-nav button").nth(3).click()
    page.wait_for_timeout(1000)
    cdp_frame(page, "Real Data: real-time monitoring")

    # ================================================================
    # MODULE 4: Data Assimilation
    # ================================================================
    print("\n=== MODULE 4: Data Assimilation ===")

    page.locator(".main-nav button").nth(3).click()
    page.wait_for_timeout(1500)

    # 4a. Latent 3D-Var
    page.select_option("#da-airfoil", "naca4412")
    page.wait_for_timeout(300)
    page.select_option("#da-algorithm", "latent_3dvar")
    page.wait_for_timeout(500)
    cdp_frame(page, "DA: Latent 3D-Var setup")

    run_btn = page.locator("#da-runBtn")
    if run_btn.count() > 0:
        run_btn.click()
    else:
        btns = page.locator("button")
        for i in range(btns.count()):
            txt = btns.nth(i).text_content() or ""
            if "同化" in txt and btns.nth(i).is_visible():
                btns.nth(i).click()
                break

    page.wait_for_timeout(2000)

    if wait_for_da_result(page, timeout=120):
        page.wait_for_timeout(2000)
        # Scroll to show full results including chart
        page.evaluate("window.scrollTo(0, 150)")
        page.wait_for_timeout(500)
        cdp_frame(page, "DA: Latent 3D-Var result (top)")
        # Scroll more to show chart
        page.evaluate("window.scrollTo(0, 450)")
        page.wait_for_timeout(500)
        cdp_frame(page, "DA: Latent 3D-Var analysis chart")
    else:
        cdp_frame(page, "DA: Latent 3D-Var (timeout)")

    # 4b. Standard 3D-Var
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(300)
    page.select_option("#da-algorithm", "3dvar")
    page.wait_for_timeout(300)
    page.evaluate("document.getElementById('da-resultsSection')?.classList.remove('visible')")

    run_btn = page.locator("#da-runBtn")
    if run_btn.count() > 0:
        run_btn.click()
    else:
        btns = page.locator("button")
        for i in range(btns.count()):
            txt = btns.nth(i).text_content() or ""
            if "同化" in txt and btns.nth(i).is_visible():
                btns.nth(i).click()
                break

    page.wait_for_timeout(2000)

    if wait_for_da_result(page, timeout=60):
        page.wait_for_timeout(2000)
        page.evaluate("window.scrollTo(0, 150)")
        page.wait_for_timeout(500)
        cdp_frame(page, "DA: Standard 3D-Var result (top)")
        page.evaluate("window.scrollTo(0, 450)")
        page.wait_for_timeout(500)
        cdp_frame(page, "DA: Standard 3D-Var analysis chart")

    # DA export
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    page.wait_for_timeout(600)
    cdp_frame(page, "DA: export assimilation data")

    browser.close()

# ================================================================
# Save GIF — mark each frame unique to prevent PIL dedup
# ================================================================
print(f"\nTotal frames: {len(frames)}")

from PIL import ImageDraw
for i, f in enumerate(frames):
    draw = ImageDraw.Draw(f)
    # Small unique marker in bottom-right corner to prevent PIL frame dedup
    for px in range(3):
        draw.point((f.width - 1 - px, f.height - 1), fill=((i * 37 + px * 91) % 256, (i * 53 + px * 17) % 256, (i * 79 + px * 43) % 256))

durations = []
for i in range(len(frames)):
    if i == 0:
        durations.append(1500)
    elif i == len(frames) - 1:
        durations.append(2000)
    else:
        durations.append(800)

gif_path = f"{OUT}/fig5_full_test_naca4412.gif"
frames[0].save(
    gif_path,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
)
size_kb = os.path.getsize(gif_path) // 1024
print(f"\nSaved: {gif_path}")
print(f"  {len(frames)} frames, {frames[0].size[0]}x{frames[0].size[1]}px, {size_kb} KB")

# Verify frame count
from PIL import Image as PilImg
verify = PilImg.open(gif_path)
n = 0
try:
    while True:
        n += 1
        verify.seek(verify.tell() + 1)
except EOFError:
    pass
print(f"  Verified: {n} frames in GIF")
