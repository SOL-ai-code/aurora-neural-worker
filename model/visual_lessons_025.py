"""Aurora 025 child-like 50-scene visual curriculum: deterministic illustration and labels.

No caption, answer or class label is written into pixels. The character is
Aurora's consistent black preteen silhouette (hoodie, jeans, bob-like hair).
The labels are used ONLY to supervise training and score test results.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W,H=384,256
COLORS={
 'red':(220,64,68),'yellow':(240,198,57),'blue':(65,130,215),
 'green':(67,162,109),'purple':(151,110,184),'orange':(229,143,74),
 'brown':(136,91,62),'white':(235,238,240)}
SKIN=(35,35,44) # black-shaded canonical silhouette, not a skin attribute

def O(kind,color,x,y,size=27,**kw): return dict(kind=kind,color=color,x=x,y=y,size=size,**kw)
def L(number,goal,teach,qa,objects,focus,**options):
    assert len(qa)>=2
    return dict(id=f'{number:02d}',goal=goal,teach=teach,questions=[{'question':q,'answer':a} for q,a in qa],
                objects=objects,focus=focus,**options)

LESSONS=[
 L(1,'Red ball',['This is a red ball.','Aurora sees the red ball.'],[('What color is the ball?','red'),('What object does Aurora see?','ball')],[O('ball','red',250,180)],'object, red'),
 L(2,'Yellow cup',['This is a yellow cup.','Aurora sees the yellow cup.'],[('What color is the cup?','yellow'),('What object does Aurora see?','cup')],[O('cup','yellow',250,180)],'object, yellow'),
 L(3,'Blue book',['This is a blue book.','Aurora sees a book.'],[('What color is the book?','blue'),('Which object is blue?','book')],[O('book','blue',250,180)],'object, blue'),
 L(4,'Green block',['This is a green block.','Aurora sees a block.'],[('What color is the block?','green'),('What is the object?','block')],[O('block','green',250,180)],'object, green'),
 L(5,'Red apple',['This is a red apple.','It is fruit.'],[('What color is the apple?','red'),('Which fruit does Aurora see?','apple')],[O('apple','red',250,180)],'apple, red'),
 L(6,'Yellow banana',['This is a yellow banana.','It is fruit.'],[('What color is the banana?','yellow'),('Which fruit does Aurora see?','banana')],[O('banana','yellow',250,180)],'banana, yellow'),
 L(7,'Blue toy car',['This is a blue toy car.','Aurora sees the car.'],[('What color is the car?','blue'),('Which toy has wheels?','car')],[O('car','blue',250,180)],'car, blue'),
 L(8,'Green leaf',['This is a green leaf.','Aurora sees a leaf.'],[('What color is the leaf?','green'),('Which object is green?','leaf')],[O('leaf','green',250,180)],'leaf, green'),
 L(9,'Red shirt',['Aurora is wearing a red shirt.','The shirt is red.'],[('What is Aurora wearing?','shirt'),('What color is Aurora\'s shirt?','red')],[], 'self, clothing, red',shirt='red'),
 L(10,'Yellow hat',['Aurora is wearing a yellow hat.','The hat is yellow.'],[('What is on Aurora\'s head?','hat'),('What color is Aurora\'s hat?','yellow')],[], 'self, clothing, yellow',hat='yellow'),
 L(11,'Red ball and yellow cup',['The ball is red.','The cup is yellow.'],[('Which object is red?','ball'),('Which object is yellow?','cup'),('What color is the ball?','red')],[O('ball','red',215,184),O('cup','yellow',303,184)],'color contrast'),
 L(12,'Blue book and green block',['The book is blue.','The block is green.'],[('What is blue?','book'),('What is green?','block'),('What color is the book?','blue')],[O('book','blue',218,184),O('block','green',303,184)],'two items'),
 L(13,'Red apple and yellow banana',['The apple is red.','The banana is yellow.'],[('Which one is a banana?','banana'),('What color is the apple?','red'),('What color is the banana?','yellow')],[O('apple','red',218,184),O('banana','yellow',303,184)],'fruit contrast'),
 L(14,'Ball left and car right',['The red ball is on the left.','The blue car is on the right.'],[('What is on the left?','ball'),('What is on the right?','car')],[O('ball','red',75,184),O('car','blue',317,184)],'left/right',avatar_x=195),
 L(15,'Cup on a block',['The yellow cup is on the green block.','The block supports the cup.'],[('What is on top?','cup'),('What is under the cup?','block')],[O('block','green',265,193,33),O('cup','yellow',265,137,23)],'on/under',stack=True),
 L(16,'Two balls',['There are two balls.','One ball is red.','One ball is yellow.'],[('How many balls are there?','two'),('What color is the left ball?','red'),('What color is the right ball?','yellow')],[O('ball','red',210,184),O('ball','yellow',303,184)],'count 2'),
 L(17,'Two cups',['There are two cups.','One cup is blue and one is green.'],[('How many cups are there?','two'),('Are the cups the same color?','no'),('What color is the left cup?','blue')],[O('cup','blue',215,184),O('cup','green',303,184)],'comparison'),
 L(18,'Big and small balls',['This is a big ball.','This is a small ball.'],[('Which ball is big?','red'),('Which ball is small?','blue')],[O('ball','red',210,185,40),O('ball','blue',306,191,17)],'size difference'),
 L(19,'Big and small books',['The blue book is big.','The red book is small.'],[('Which book is big?','blue'),('Which book is small?','red')],[O('book','blue',210,185,41),O('book','red',307,191,17)],'size and color'),
 L(20,'Apple and book on table',['The apple and the book are on the table.'],[('What fruit is on the table?','apple'),('What else is on the table?','book')],[O('apple','red',225,142,25),O('book','blue',310,142,25)],'on the table',table=True),
 L(21,'One red ball',['There is one red ball.'],[('How many balls are there?','one'),('What color is the ball?','red')],[O('ball','red',250,185)],'count 1'),
 L(22,'Two yellow cups',['There are two yellow cups.'],[('How many cups are there?','two'),('What color are the cups?','yellow')],[O('cup','yellow',215,184),O('cup','yellow',303,184)],'count 2'),
 L(23,'Three blue books',['There are three blue books.'],[('How many books are there?','three'),('What color are the books?','blue')],[O('book','blue',190,187,23),O('book','blue',261,187,23),O('book','blue',332,187,23)],'count 3'),
 L(24,'Four green blocks',['There are four green blocks.'],[('How many blocks are there?','four'),('What color are the blocks?','green')],[O('block','green',181,190,22),O('block','green',232,190,22),O('block','green',283,190,22),O('block','green',334,190,22)],'count 4'),
 L(25,'Two balls and a cup',['There are two balls and one cup.'],[('How many balls are there?','two'),('How many cups are there?','one'),('What color is the cup?','yellow')],[O('ball','red',195,186,23),O('ball','blue',264,186,23),O('cup','yellow',332,186,23)],'category count'),
 L(26,'Two red and two yellow',['There are two red objects and two yellow objects.'],[('How many red objects?','two'),('How many yellow objects?','two')],[O('ball','red',179,190,20),O('block','red',231,190,20),O('cup','yellow',283,190,20),O('book','yellow',335,190,20)],'color count'),
 L(27,'Three bananas and one apple',['There are three bananas and one apple.'],[('How many bananas are there?','three'),('How many apples are there?','one'),('Which fruit is more common?','banana')],[O('banana','yellow',181,191,20),O('banana','yellow',232,191,20),O('banana','yellow',283,191,20),O('apple','red',334,191,20)],'fruit grouping'),
 L(28,'Three objects near Aurora',['Aurora is near three objects.'],[('How many objects are near Aurora?','three'),('Which object is red?','ball')],[O('ball','red',177,185,21),O('cup','yellow',224,185,21),O('book','blue',271,185,21)],'near and counting'),
 L(29,'Two on table and two on floor',['Two objects are on the table.','Two objects are on the floor.'],[('How many objects are on the table?','two'),('How many objects are on the floor?','two')],[O('ball','red',213,132,18),O('cup','yellow',275,132,18),O('book','blue',222,220,18),O('block','green',306,220,18)],'location groups',table=True),
 L(30,'Blocks of four colors',['There are red, yellow, blue, and green blocks.'],[('How many blocks are there?','four'),('What color is the first block?','red'),('What color is the last block?','green')],[O('block','red',181,190,21),O('block','yellow',230,190,21),O('block','blue',279,190,21),O('block','green',328,190,21)],'color inventory'),
 L(31,'Left and right of Aurora',['The ball is to the left of Aurora.','The cup is to her right.'],[('What is on Aurora\'s left?','ball'),('What is on Aurora\'s right?','cup')],[O('ball','red',73,185,24),O('cup','yellow',321,185,24)],'self/spatial',avatar_x=192),
 L(32,'In front and behind',['The book is in front of Aurora.','The block is behind Aurora.'],[('What is behind Aurora?','block'),('What is in front of Aurora?','book')],[O('block','green',200,103,25,behind=True),O('book','blue',201,215,25)],'depth',avatar_x=199),
 L(33,'Cup on table, ball under',['The cup is on the table.','The ball is under the table.'],[('What is under the table?','ball'),('What is on the table?','cup')],[O('cup','yellow',257,138,21),O('ball','red',279,221,22)],'on/under',table=True),
 L(34,'Apple next to banana',['The apple is next to the banana.'],[('What is next to the banana?','apple'),('What color is the apple?','red')],[O('apple','red',236,187,23),O('banana','yellow',295,187,23)],'next to'),
 L(35,'Cup between ball and book',['The cup is between the ball and the book.'],[('What is between the ball and the book?','cup'),('What object is on the right?','book')],[O('ball','red',187,188,22),O('cup','yellow',258,188,22),O('book','blue',331,188,22)],'between'),
 L(36,'Near ball and far car',['The red ball is near Aurora.','The blue car is far away.'],[('Which object is far away?','car'),('Which object is near Aurora?','ball')],[O('ball','red',165,188,22),O('car','blue',347,188,20)],'distance'),
 L(37,'Block in the corner',['The green block is in the corner.'],[('Which object is in the corner?','block'),('What color is the block?','green')],[O('block','green',352,215,21)],'corner'),
 L(38,'Star top, ball bottom',['The yellow star is at the top.','The red ball is at the bottom.'],[('What is at the top?','star'),('What is at the bottom?','ball')],[O('star','yellow',249,70,21),O('ball','red',249,204,21)],'top/bottom'),
 L(39,'First, second, third',['The ball is first.','The cup is second.','The book is third.'],[('Which object is second?','cup'),('Which object is third?','book'),('Which object is first?','ball')],[O('ball','red',190,186,23),O('cup','yellow',264,186,23),O('book','blue',337,186,23)],'ordinal position'),
 L(40,'Red objects on left, yellow on right',['Red objects are on the left.','Yellow objects are on the right.'],[('Which side has the red objects?','left'),('Which side has the yellow objects?','right')],[O('ball','red',176,188,20),O('block','red',220,188,20),O('book','yellow',297,188,20),O('cup','yellow',343,188,20)],'sorting'),
 L(41,'Aurora holding a red ball',['Aurora is holding a red ball.'],[('What is Aurora holding?','ball'),('What color is the ball?','red')],[O('ball','red',143,155,21)],'self/holding',pose='hold'),
 L(42,'Aurora touching a yellow cup',['Aurora is touching the yellow cup.'],[('What is Aurora touching?','cup'),('What color is the cup?','yellow')],[O('cup','yellow',151,166,22)],'self/touching',pose='point'),
 L(43,'Aurora looking at a blue book',['Aurora is looking at the blue book.'],[('What is Aurora looking at?','book'),('What color is the book?','blue')],[O('book','blue',205,171,25)],'self/looking',pose='look'),
 L(44,'Aurora picking up green block',['Aurora is picking up the green block.'],[('What is Aurora picking up?','block'),('What color is the block?','green')],[O('block','green',150,167,22)],'self/picking up',pose='hold'),
 L(45,'Aurora puts ball on table',['Aurora puts the red ball on the table.'],[('Where did Aurora put the ball?','table'),('What color is the ball?','red')],[O('ball','red',271,140,24)],'action/result',table=True,pose='point'),
 L(46,'Aurora carries two objects',['Aurora carries a yellow cup and a blue book.'],[('How many objects is Aurora carrying?','two'),('What color is the cup?','yellow'),('What color is the book?','blue')],[O('cup','yellow',148,152,20),O('book','blue',187,166,20)],'self/multiple',pose='hold'),
 L(47,'Aurora points to banana',['Aurora is pointing to the banana.'],[('What is Aurora pointing to?','banana'),('What color is the banana?','yellow')],[O('banana','yellow',203,168,23)],'gesture',pose='point'),
 L(48,'Aurora chooses red apple',['Aurora chooses the red apple, not the yellow banana.'],[('What does Aurora choose?','apple'),('What color is the chosen fruit?','red')],[O('apple','red',151,167,22),O('banana','yellow',296,181,23)],'selection/contrast',pose='point'),
 L(49,'Aurora before and after',['Before, Aurora has nothing.','Now she is holding a ball.'],[('What did Aurora pick up?','ball'),('What changed?','holding')],[O('ball','red',319,169,19)],'change over time',layout='before_after'),
 L(50,'Integrated scene',['Aurora sees a red ball, a yellow cup, a blue book and a green block.','Aurora is holding the ball.'],[('What is Aurora holding?','ball'),('How many objects are there?','four'),('Which object is blue?','book'),('Which object is green?','block')],[O('ball','red',146,157,19),O('cup','yellow',208,188,19),O('book','blue',266,188,19),O('block','green',329,188,19)],'integration',pose='hold'),
]
assert len(LESSONS)==50 and [x['id'] for x in LESSONS]==[f'{i:02d}' for i in range(1,51)]

def dim(color,delta):return tuple(max(0,min(255,c+delta)) for c in color)
def ellipse(d,xy,fill,outline=None,width=2): d.ellipse(tuple(int(v) for v in xy),fill=fill,outline=outline,width=width)
def rectangle(d,xy,fill,outline=None,width=2): d.rectangle(tuple(int(v) for v in xy),fill=fill,outline=outline,width=width)
def polygon(d,xy,fill,outline=None,width=2):d.polygon([(int(a),int(b)) for a,b in xy],fill=fill);d.line([(int(a),int(b)) for a,b in xy]+[(int(xy[0][0]),int(xy[0][1]))],fill=outline or fill,width=width) if outline else None

def draw_aurora(d,x=93,y=218,s=1,pose='stand',shirt=None,hat=None):
    """One stable gender-neutral, pure-shadow hoodie/jeans bob-hair silhouette."""
    def p(px,py):return (int(x+(px-93)*s),int(y+(py-218)*s))
    def area(box):a,b,c,e=box;return p(a,b)+p(c,e)
    black=(24,29,39)
    # feet and jeans
    polygon(d,[p(81,181),p(104,181),p(102,214),p(96,216),p(92,198),p(90,215),p(82,215)],black)
    d.line([p(91,187),p(90,210)],fill=(47,52,62),width=max(1,int(2*s)))
    ellipse(d,area((73,211,91,220)),black);ellipse(d,area((94,211,112,220)),black)
    # torso hoodie
    polygon(d,[p(73,148),p(84,140),p(102,140),p(112,149),p(105,188),p(80,189)],black)
    if shirt:
        col=COLORS[shirt];polygon(d,[p(84,155),p(103,155),p(100,178),p(87,178)],col)
    # bob hair + head: dark silhouette
    ellipse(d,area((75,91,110,131)),black)
    ellipse(d,area((79,94,107,126)),black)
    d.pieslice(area((78,104,110,139)),0,180,fill=black)
    # arms to convey a few visual actions
    if pose in ('hold','point'):
        d.line([p(105,151),p(126,162),p(141,163)],fill=black,width=max(4,int(10*s)))
        ellipse(d,area((136,158,145,167)),black)
    else:
        d.line([p(78,152),p(69,182)],fill=black,width=max(4,int(9*s)))
        d.line([p(110,152),p(118,185)],fill=black,width=max(4,int(9*s)))
    if hat:
        col=COLORS[hat];d.pieslice(area((72,80,115,114)),180,360,fill=col)
        d.line([p(69,100),p(117,100)],fill=dim(col,-55),width=max(3,int(5*s)))

def draw_object(d,obj,rng):
    kind=obj['kind'];x=int(obj['x']);y=int(obj['y']);z=int(obj.get('size',25));
    color=COLORS[obj['color']];outline=dim(color,-75);shine=dim(color,35)
    if kind in ('ball','apple'):
        ellipse(d,(x-z,y-z,x+z,y+z),color,outline,2)
        ellipse(d,(x-z*.54,y-z*.64,x-z*.20,y-z*.27),shine)
        if kind=='apple':
            d.line([(x,y-z+4),(x+3,y-z-8)],fill=(87,68,41),width=3)
            ellipse(d,(x+1,y-z-11,x+13,y-z+1),COLORS['green'])
    elif kind=='cup':
        polygon(d,[(x-z,y-z*.82),(x+z,y-z*.82),(x+z*.72,y+z),(x-z*.72,y+z)],color,outline)
        d.arc((x+z*.4,y-z*.35,x+z*1.45,y+z*.55),-95,95,fill=outline,width=4)
        d.line([(x-z,y-z*.78),(x+z,y-z*.78)],fill=shine,width=3)
    elif kind=='book':
        pts=[(x-z,y-z*.70),(x+z*.92,y-z),(x+z*.92,y+z*.75),(x-z,y+z)]
        polygon(d,pts,color,outline)
        d.line([(x-z*.78,y-z*.55),(x-z*.78,y+z*.82)],fill=shine,width=3)
        d.line([(x-z*.65,y+z*.72),(x+z*.80,y+z*.53)],fill=(237,235,214),width=3)
    elif kind=='block':
        rectangle(d,(x-z,y-z,x+z,y+z),color,outline,3)
        polygon(d,[(x-z,y-z),(x-z*.7,y-z*1.15),(x+z*1.14,y-z*1.15),(x+z,y-z)],shine)
        d.line([(x+z,y-z),(x+z,y+z)],fill=outline,width=3)
    elif kind=='banana':
        d.arc((x-z*1.15,y-z*.8,x+z*1.15,y+z*.8),14,163,fill=color,width=max(5,int(z*.45)))
        d.arc((x-z*1.08,y-z*.65,x+z*1.08,y+z*.85),16,162,fill=outline,width=2)
    elif kind=='car':
        polygon(d,[(x-z*1.2,y+z*.55),(x-z,y-z*.20),(x-z*.5,y-z*.20),(x-z*.16,y-z*.8),(x+z*.6,y-z*.8),(x+z*.92,y-z*.18),(x+z*1.2,y+z*.08),(x+z*1.2,y+z*.55)],color,outline)
        ellipse(d,(x-z*.84,y+z*.35,x-z*.43,y+z*.85),(35,39,48))
        ellipse(d,(x+z*.42,y+z*.35,x+z*.84,y+z*.85),(35,39,48))
    elif kind=='leaf':
        ellipse(d,(x-z,y-z*.6,x+z,y+z*.6),color,outline)
        d.line([(x-z,y),(x+z,y)],fill=dim(color,-55),width=2)
    elif kind=='star':
        pts=[]
        for i in range(10):
            a=math.pi*i/5-math.pi/2;radius=z if i%2==0 else z*.43
            pts.append((x+radius*math.cos(a),y+radius*math.sin(a)))
        polygon(d,pts,color,outline)
    else:raise ValueError(kind)

def render(lesson,seed=0,variant=0):
    rng=random.Random(seed+int(lesson['id'])*19733+variant*1009)
    palette=[(247,246,240),(244,249,253),(251,247,239)]
    bg=palette[0] if variant==0 else rng.choice(palette)
    im=Image.new('RGB',(W,H),bg);d=ImageDraw.Draw(im)
    # horizon and shadow ground are context, never labels or words
    rectangle(d,(0,220,W,H),dim(bg,-11))
    d.line([(0,220),(W,220)],fill=dim(bg,-25),width=2)
    x=int(lesson.get('avatar_x',93));pose=lesson.get('pose','stand')
    objects=[dict(v) for v in lesson['objects']]
    if variant:
        for o in objects:
            if lesson.get('layout')!='before_after' and not lesson.get('stack'):
                o['x']+=rng.randrange(-3,4);o['y']+=rng.randrange(-3,4)
            o['size']=max(16,int(o.get('size',25)*rng.uniform(.95,1.05)))
    if lesson.get('layout')=='before_after':
        d.line([(192,20),(192,240)],fill=(179,183,187),width=3)
        draw_aurora(d,105,221,.82,'stand')
        draw_aurora(d,284,221,.82,'hold')
        # put only after-state ball in right panel, no printed BEFORE/AFTER text
        draw_object(d,dict(objects[0],x=326,y=166),rng)
        return im
    if lesson.get('table'):
        rectangle(d,(178,169,351,178),(162,116,76),(106,76,51),3)
        rectangle(d,(190,178,200,239),(151,108,72))
        rectangle(d,(330,178,340,239),(151,108,72))
    for obj in objects:
        if obj.get('behind'):draw_object(d,obj,rng)
    draw_aurora(d,x,218,1,pose,lesson.get('shirt'),lesson.get('hat'))
    for obj in objects:
        if not obj.get('behind'):draw_object(d,obj,rng)
    return im

def export(root,variations=4,holdout=2):
    root=Path(root);(root/'images').mkdir(parents=True,exist_ok=True)
    record=[]
    for lesson in LESSONS:
        lid=lesson['id']
        paths=[]
        for v in range(variations+holdout+1):
            split=('canonical' if v==0 else 'train' if v<=variations else 'holdout')
            file=f'images/aurora_{lid}_{split}_{v:02d}.png'
            render(lesson,variant=v,seed=20261214+(17 if split=='holdout' else 0)).save(root/file,optimize=True)
            paths.append({'file':file,'split':split})
        clean={k:v for k,v in lesson.items() if k!='objects'}
        clean['images']=paths
        record.append(clean)
    manifest={'project':'Aurora image grounded language lessons','experiment':'025','count':len(record),
       'identity':'consistent gender-neutral solid-black preteen silhouette, hoodie, jeans, rounded hair',
       'no_pretrained_llm':True,'no_captions_inside_images':True,
       'split':'canonical plus 4 training variants and 2 held-out variants per lesson',
       'lessons':record}
    (root/'lessons.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',default='aurora_lessons_025')
    p.add_argument('--variations',type=int,default=4)
    p.add_argument('--holdout',type=int,default=2)
    args=p.parse_args()
    out=export(args.out,args.variations,args.holdout)
    print('AURORA_025_IMAGES_GENERATED',out['count'],sum(len(x['images']) for x in out['lessons']))