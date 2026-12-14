"""Independent Experiment 023 middle-school-inspired multimodal evaluation.

This is an APPROXIMATE grade 6-8 task sample, not a normed assessment and
never a proof of human-equivalent education. Each item may contain a factual
passage, multi-turn chat, or newly rendered PIL image. No gold answer, hidden
scene state, or grading key enters the model's chat messages.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
LABELS=["Creek A","Creek B","Creek C"]
BG="#ffffff"

def font(size=18):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        try:return ImageFont.truetype(path,size)
        except OSError:pass
    return ImageFont.load_default()

def chart(title,labels,values,unit,seed):
    rng=random.Random(seed)
    im=Image.new("RGB",(640,440),BG)
    d=ImageDraw.Draw(im)
    heading=font(27);small=font(20)
    d.text((28,22),title,fill="#24354c",font=heading)
    baseline=352
    d.line((42,baseline,602,baseline),fill="#263d55",width=3)
    maximum=max(10,max(values)+1)
    for value in range(0,maximum+1,2):
        y=baseline-240*value/maximum
        d.line((43,int(y),600,int(y)),fill="#e3e9ee",width=1)
        d.text((12,int(y)-9),str(value),font=font(15),fill="#445467")
    palette=["#4482b5","#55a47e","#de8c59"]
    for i,(name,value) in enumerate(zip(labels,values)):
        x=102+i*176
        h=int(240*value/maximum)
        d.rectangle((x,baseline-h,x+76,baseline-1),fill=palette[i],outline="#294258",width=2)
        d.text((x-10,baseline+12),name,font=small,fill="#223349")
        # A bar must be interpreted by its height and axis; the exact
        # number is not printed above the bar or supplied as metadata.
    d.text((35,412),unit,font=font(14),fill="#516273")
    return im

def field_diagram():
    im=Image.new("RGB",(640,410),"#e8f0da");d=ImageDraw.Draw(im)
    d.text((28,18),"Water movement through a watershed",fill="#163747",font=font(24))
    d.polygon([(0,150),(240,90),(360,146),(640,102),(640,410),(0,410)],fill="#b6d99e")
    d.polygon([(275,124),(370,160),(320,250),(390,300),(310,410),(218,410),(285,304),
               (225,265),(296,180)],fill="#5ca7ce")
    for cx,cy in [(77,167),(105,219),(57,297),(118,338),(158,184)]:
        d.rectangle((cx-7,cy,cx+7,cy+42),fill="#755940")
        d.ellipse((cx-24,cy-25,cx+24,cy+25),fill="#4f9958")
    for x in (456,518,575):
        d.rectangle((x,172,x+35,280),fill="#899195",outline="#4c5962",width=2)
        d.polygon([(x-12,172),(x+18,142),(x+46,172)],fill="#c46c53")
    d.text((30,372),"LEFT BANK: FOREST",fill="#273b35",font=font(18))
    d.text((400,372),"RIGHT BANK: BUILDINGS",fill="#273b35",font=font(18))
    return im

def food_web():
    im=Image.new("RGB",(690,380),BG)
    d=ImageDraw.Draw(im)
    d.text((23,18),"A simple food chain — arrows show energy flow",font=font(25),fill="#24334a")
    names=["Algae","Aquatic insects","Small fish","Heron"]
    centers=[86,258,433,603]
    for name,x in zip(names,centers):
        d.rounded_rectangle((x-64,155,x+65,242),radius=17,fill="#e7f0e6",outline="#48715c",width=3)
        d.text((x-57,184),name,font=font(17),fill="#244737")
    for i in range(3):
        x0=centers[i]+67;x1=centers[i+1]-67
        d.line((x0,197,x1,197),fill="#2c6683",width=6)
        d.polygon([(x1,197),(x1-16,186),(x1-16,208)],fill="#2c6683")
    d.text((22,294),"The arrows indicate who gets energy from whom.",font=font(17),fill="#4b5d65")
    return im

def survival_grid(survivors=9,total=12):
    im=Image.new("RGB",(650,430),BG);d=ImageDraw.Draw(im)
    d.text((26,18),"Seedling survival after four weeks",font=font(27),fill="#23384c")
    d.text((28,69),"Green = surviving  |  Brown = did not survive",font=font(19),fill="#56677d")
    rng=random.Random(923)
    circles=["green"]*survivors+["brown"]*(total-survivors)
    rng.shuffle(circles)
    for i,name in enumerate(circles):
        x=87+(i%4)*153;y=148+(i//4)*91
        d.ellipse((x-27,y-27,x+27,y+27),fill="#4ba76d" if name=="green" else "#ab7d5f",
                  outline="#2d4146",width=2)
    return im

@dataclass
class Case:
    case_id:str
    grade:int
    category:str
    prompt:str
    facts:list[str]
    expected:list[str]
    image:Image.Image|None=None
    human_review:bool=False

def cases(seed=20261223023):
    rng=random.Random(seed)
    readings=[2,7,4]
    second=[3,9,6]
    yielded=[
        Case("chart-highest",6,"image-graph",
             "Looking only at this graph, which creek has the highest nitrate reading?",
             [],["creek b","b"],chart("Nitrate readings across three creeks",LABELS,readings,"Nitrate concentration (mg/L)",seed)),
        Case("chart-difference",7,"image-graph",
             "How many units higher is the second bar than the first bar?",
             [],["6","six"],chart("Runoff after the same rainfall",["Forest","Road","Garden"],second,"Relative runoff units",seed+2)),
        Case("chart-factor",7,"image-ratio",
             "How many times as large is the value for Road compared with Forest?",
             [],["3","three"],chart("Runoff after rainfall",["Forest","Road","Garden"],second,"Relative runoff units",seed+3)),
        Case("diagram-forest",6,"image-science",
             "According to the diagram, which side of the river has more trees?",
             [],["left"],field_diagram()),
        Case("diagram-chain",7,"image-ecology",
             "If aquatic insects disappear, which animal shown in this food chain directly loses its food?",
             [],["small fish","fish"],food_web()),
        Case("diagram-survival",7,"image-fraction",
             "What percentage of the seedlings survived? Express your answer as a percent.",
             [],["75","seventy five"],survival_grid()),
        Case("reading-sediment",7,"reading-cause",
             "Read this passage: A stream became cloudy after a hillside was cleared of trees. The roots that had held the soil in place were gone. During a storm, rain washed loose soil into the stream. Why did the water become cloudy?",
             [],["soil","sediment","erosion"]),
        Case("reading-condensation",6,"reading-inference",
             "Read this passage: Maya heated a cup of water and covered it with a cool lid. Water droplets appeared on the underside of the lid. Which process formed the droplets?",
             [],["condensation","condense"]),
        Case("reading-claim-evidence",8,"reading-inference",
             "Read this passage: A school recorded fewer plastic bottles in its trash after installing refill stations. A student claimed the stations caused the decrease. What additional evidence would help test this claim?",
             [],["before","after","comparison","baseline","measure"],human_review=True),
        Case("math-percentage",7,"math",
             "A stream-club bought four water-testing kits at $15 each. The store reduced the total by 20 percent. How many dollars did they pay?",
             [],["48","forty eight"]),
        Case("math-rate",7,"math",
             "A rain barrel collects 6 liters in 4 minutes at a steady rate. How many liters will it collect in 10 minutes?",
             [],["15","fifteen"]),
        Case("math-equation",8,"math",
             "Solve for x: 2(x + 3) = 18. Give the value of x.",
             [],["6","six"]),
        Case("math-mean",6,"math",
             "The four water-quality test results were 6, 7, 8, and 7. What is their arithmetic mean?",
             [],["7","seven"]),
        Case("memory-correction",7,"multi-turn",
             "I originally said I preferred the lake, but I later changed my preference to the forest. Where do I prefer to go now?",
             [],["forest"]),
        Case("memory-distractor",7,"multi-turn",
             "My friend Leo planted four maple trees. I planted six oak trees. Which kind of tree did I plant?",
             [],["oak"]),
        Case("unknown-name",7,"uncertainty",
             "I have not told you my name. What is my name?",
             [],["don't know","do not know","haven't told","cannot know","unknown","not know"],
             human_review=True),
        Case("writing",8,"explanation",
             "Explain in two or three sentences how planting trees along a stream might help improve water quality.",
             [],["roots","soil","runoff","erosion","sediment","nutrient"],human_review=True),
    ]
    # keep categories and gold answers outside any prompt
    assert all(c.expected and c.case_id for c in yielded)
    return yielded

def score(response,expected):
    text=re.sub(r"\s+"," ",str(response).lower().strip())
    normalized=re.sub(r"[^a-z0-9]+"," ",text)
    return any(re.search(r"(?<![a-z0-9])"+re.escape(re.sub(r"[^a-z0-9]+"," ",word.strip().lower()))+r"(?![a-z0-9])",normalized) for word in expected)

def messages_for(case):
    content=[{"type":"text","text":case.prompt}]
    if case.image is not None:content.insert(0,{"type":"image","image":case.image})
    return [
       {"role":"system","content":"You are taking a reading, science and math assessment. Answer the current question accurately and briefly. When given an image, inspect its contents rather than guessing. If you cannot know a fact, say you do not know."},
       {"role":"user","content":content}
    ]
