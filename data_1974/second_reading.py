"""Marks every cell on the scan with its value in hits.csv: red box = missed, blue bar = found. For checking by eye."""
import sys,json,numpy as np
sys.path.insert(0,sys.argv[2]); import extract as X
from PIL import Image,ImageDraw
T=np.genfromtxt(sys.argv[2]+'/hits.csv',delimiter=',',skip_header=1,dtype=int); V={(r[0],r[1]):r[2:] for r in T}
Q={(a,b,c):(y,x) for a,b,c,y,x in json.load(open(sys.argv[2]+'/positions.json'))}
for s in X.P:
    for p,(a,b) in X.P[s].items():
        im=Image.open(f'{sys.argv[1]}/page{p}.png').convert('RGB'); d=ImageDraw.Draw(im)
        for i in range(a,b+1):
            for j in range(15):
                y,x=Q[(s,i,j)]
                if V[(s,i)][j]: d.line((x-48,y+9,x+2,y+9),fill=(0,90,255),width=2)
                else: d.rectangle((x-52,y-9,x+4,y+9),outline=(255,0,0))
        ys=[Q[(s,i,j)][0] for i in(a,b) for j in range(15)]
        im=im.crop((200,int(min(ys))-25,1790,int(max(ys))+25)); im.save(f'{sys.argv[1]}/check{p}.png'); print(p,im.size)
