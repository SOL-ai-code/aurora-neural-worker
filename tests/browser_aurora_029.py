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
    page.locator("#smileFace").click()
    page.wait_for_timeout(500)
    page.screenshot(path="browser-results/aurora-029-smile.png",full_page=True)
    page.locator("#handClose").click()
    page.wait_for_timeout(350)
    page.screenshot(path="browser-results/aurora-029-hand-closeup.png",full_page=True)

    (Path("browser-results")/"result.json").write_text(json.dumps(
        {"model":model,"status":status,"objects":count,"pageerrors":exceptions},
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
    phone.screenshot(path="browser-results/aurora-029-mobile-in-world.png",full_page=True)
    phone.locator("#toggleControls").click()
    phone.screenshot(path="browser-results/aurora-029-mobile-controls.png",full_page=True)
    print("MOBILE MODEL:",phone_model)
    browser.close()
    assert "skinned GLB body active" in phone_model,phone_model
    assert "skinned GLB body active" in model,model
    assert "154 saved objects" in count,count
    assert not exceptions,exceptions
