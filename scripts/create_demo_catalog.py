"""Generate a small illustrative catalog so the app works without downloading data."""
from PIL import Image,ImageDraw
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'data/demo'; OUT.mkdir(parents=True,exist_ok=True)
items=[('demo-001','Rust linen shirt','Apparel','#b86b4b','shirt'),('demo-002','Ivory relaxed blouse','Apparel','#e9dfca','shirt'),('demo-003','Midnight tailored jacket','Apparel','#29313e','jacket'),('demo-004','Olive utility jacket','Apparel','#777b52','jacket'),('demo-005','Rose pleated skirt','Apparel','#c98f9e','skirt'),('demo-006','Cream knit sweater','Apparel','#d9c9ae','sweater'),('demo-007','Cognac crossbody bag','Accessories','#9b6239','bag'),('demo-008','Black minimal tote','Accessories','#272727','bag'),('demo-009','White low-top sneakers','Footwear','#f2f0e9','shoe'),('demo-010','Terracotta wide-leg pants','Apparel','#b76e4c','pants'),('demo-011','Sage summer dress','Apparel','#9eaf99','dress'),('demo-012','Blue denim shirt','Apparel','#597da0','shirt')]
rows=[]
for pid,title,cat,color,kind in items:
    im=Image.new('RGB',(480,600),'#f3eee7'); d=ImageDraw.Draw(im); c=color
    # editorial studio card with a simplified garment silhouette
    if kind=='shirt':
        d.polygon([(150,130),(205,95),(240,125),(275,95),(330,130),(300,215),(280,195),(280,455),(200,455),(200,195),(180,215)],fill=c)
        d.line([(240,125),(240,270)],fill='#f3eee7',width=7)
    elif kind=='jacket':
        d.polygon([(145,130),(205,90),(240,125),(275,90),(335,130),(310,465),(170,465)],fill=c); d.line([(240,125),(240,465)],fill='#d6c8b6',width=5)
    elif kind=='skirt': d.polygon([(190,140),(290,140),(350,470),(130,470)],fill=c)
    elif kind=='sweater': d.polygon([(150,135),(205,95),(240,125),(275,95),(330,135),(300,235),(275,205),(275,455),(205,455),(205,205),(180,235)],fill=c)
    elif kind=='bag':
        d.rounded_rectangle((140,210,340,430),radius=25,fill=c); d.arc((175,130,305,300),180,360,fill=c,width=18)
    elif kind=='shoe':
        d.rounded_rectangle((95,320,380,425),radius=45,fill=c); d.line((140,355,250,355),fill='#9b968d',width=7)
    elif kind=='pants': d.polygon([(160,130),(320,130),(300,470),(245,470),(230,270),(210,470),(155,470)],fill=c)
    elif kind=='dress': d.polygon([(190,125),(290,125),(320,220),(285,220),(360,475),(120,475),(195,220),(160,220)],fill=c)
    d.text((24,24),'THREADS / STUDIO',fill='#81766d'); d.text((24,555),title.upper(),fill='#544a42')
    path=OUT/f'{pid}.jpg'; im.save(path,quality=90)
    rows.append({'id':pid,'productDisplayName':title,'masterCategory':cat,'image_path':str(path.relative_to(ROOT))})
with open(OUT/'demo_styles.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(f'Created {len(rows)} demo products in {OUT}')
