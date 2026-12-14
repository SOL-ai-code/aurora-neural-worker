from pathlib import Path
import json
from playwright.sync_api import sync_playwright

URL="https://aurora-neural-worker-production.up.railway.app/world3d"
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=["--use-gl=angle","--use-angle=swiftshader",
         "--enable-webgl","--disable-web-security","--disable-gpu-sandbox"])
    page=browser.new_page(viewport={"width":1080,"height":850},device_scale_factor=1)
    exceptions=[]
    page.on("pageerror",lambda error: exceptions.append(str(error)))
    page.goto(URL,wait_until="domcontentloaded",timeout=70000)
    page.locator("canvas").first.wait_for(timeout=60000)
    try:
        page.wait_for_function("""() => {
            const node=document.getElementById('modelStatus');
            return !!node && (node.textContent.includes('skinned GLB body active')||
              node.textContent.includes('unavailable'));
        }""",timeout=60000)
    except Exception as ex:
        print("MODEL_WAIT_TIMEOUT",str(ex))
    model=page.locator("#modelStatus").inner_text()
    status=page.locator("#status").inner_text()
    count=page.locator("#count").inner_text()
    Path("browser-results").mkdir(exist_ok=True)
    page.screenshot(path="browser-results/aurora-029-in-world.png",full_page=True)
    page.locator("#faceClose").click()
    page.wait_for_timeout(450)
    page.screenshot(path="browser-results/aurora-029-face-closeup.png",full_page=True)
    assert page.locator("#pick").count()==0
    assert page.locator("#drop").count()==0
    assert page.locator("#smileFace").count()==0
    assert page.locator("[data-move]").count()==0
    page.wait_for_function("""() => {
      const n=document.getElementById('autonomyStatus');
      return !!n && (n.textContent.includes('Original Aurora ·') ||
         n.textContent.includes('Original motor connection unavailable'));
    }""",timeout=30000)
    read_only=page.locator("#autonomyStatus").inner_text()
    recorded_pose=page.locator("#poseStatus").inner_text()
    last_action=page.locator("#lastAction").inner_text()
    assert read_only.startswith("Original Aurora"),read_only
    assert "neural executive connected" in read_only,read_only
    assert "Recorded position:" in recorded_pose,recorded_pose
    assert "recorded motor event" in last_action,last_action
    assert "Verified original neural frame" in last_action,last_action
    assert "motor goal 63" in last_action,last_action
    page.locator("#orbit").click()
    page.keyboard.press("ArrowUp")
    page.wait_for_timeout(400)
    # Arrow keys must never control her actual 3D body; no movement input
    # handlers or motor controls exist in the spectator viewer.
    page.screenshot(path="browser-results/aurora-029-spectator.png",full_page=True)
    page.locator("#handClose").click()
    page.wait_for_timeout(350)
    page.screenshot(path="browser-results/aurora-029-hand-closeup.png",full_page=True)

    (Path("browser-results")/"result.json").write_text(json.dumps(
        {"model":model,"status":status,"objects":count,"read_only":read_only,"pose":recorded_pose,
         "latest_motor_action":last_action,"pageerrors":exceptions},
        indent=2))
    print("MODEL:",model)
    print("SCENE:",status)
    print("OBJECTS:",count)
    print("ERRORS:",exceptions)
    phone=browser.new_page(viewport={"width":430,"height":920},
        device_scale_factor=1,is_mobile=True,has_touch=True)
    phone.on("pageerror",lambda error: exceptions.append("mobile:"+str(error)))
    phone.goto(URL,wait_until="domcontentloaded",timeout=70000)
    phone.locator("#toggleControls").wait_for(timeout=60000)
    phone.wait_for_function("""() => {
       const x=document.getElementById('modelStatus');
       return !!x && (x.textContent.includes('skinned GLB body active')||
         x.textContent.includes('unavailable'));
    }""",timeout=70000)
    phone_model=phone.locator("#modelStatus").inner_text()
    assert phone.locator("[data-move]").count()==0
    assert phone.locator("#pick").count()==0
    # CI software GL renderer can exceed screenshot deadlines on mobile;
    # the functional assertions below test the real viewer independently.
    phone.locator("#toggleControls").click()
    assert phone.locator("#controlPanel").evaluate(
        "(el) => el.classList.contains('open')"
    ),"Mobile spectator panel did not open"
    try:
        phone.screenshot(path="browser-results/aurora-029-mobile-controls.png",
                         full_page=False, timeout=6500, animations="disabled")
    except Exception as exc:
        print("OPTIONAL_MOBILE_SCREENSHOT_SKIPPED",type(exc).__name__)
    print("MOBILE MODEL:",phone_model)
    browser.close()
    assert "skinned GLB body active" in phone_model,phone_model
    assert "skinned GLB body active" in model,model
    assert "saved objects represented in 3D" in count,count
    assert not exceptions,exceptions
