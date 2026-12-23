from PIL import Image
import numpy as np
from scipy import ndimage
D="/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f134cd04-ccd9-49b4-80c9-addbbe16a868/"
K=Image.open(D+"pixel_character_sheet_1798044246145.jpg").convert("RGB")
M=Image.open(D+"pixel_monsters_items_1798044326777.jpg").convert("RGB")
T=Image.open(D+"pixel_tileset_1798044312296.jpg").convert("RGB")
print(K.size,M.size,T.size)
O="/home/antigravity/pixelgame/assets/"
GRAY=False
def key(im,tol=38):
    a=np.array(im).astype(int)
    bg=np.median(np.concatenate([a[0,:],a[-1,:]]),axis=0)
    d=np.abs(a-bg).sum(2)
    fg=d>tol
    if GRAY: fg=~(((a.max(2)-a.min(2))<18)&(a.max(2)>140))
    # background = non-fg connected to the border
    lab,n=ndimage.label(~fg)
    border=set(lab[0,:])|set(lab[-1,:])|set(lab[:,0])|set(lab[:,-1]); border.discard(0)
    bgm=np.isin(lab,list(border))
    fg=~bgm
    fg=ndimage.binary_opening(fg,iterations=1)
    # keep largest components only
    lab,n=ndimage.label(fg)
    if n>1:
        sizes=ndimage.sum(fg,lab,range(1,n+1))
        keep=[i+1 for i,s in enumerate(sizes) if s>max(30,sizes.max()*0.03)]
        fg=np.isin(lab,keep)
    out=np.dstack([a.astype(np.uint8),(fg*255).astype(np.uint8)])
    return Image.fromarray(out,"RGBA")
def save(src,box,name,h=None,w=None,tile=False):
    c=src.crop(box)
    if tile: im=c.convert("RGBA")
    else:
        im=key(c); bb=im.getbbox(); im=im.crop(bb)
    if h: im=im.resize((max(1,round(im.width*h/im.height)),h),Image.LANCZOS)
    if w and tile: im=im.resize((w,w),Image.LANCZOS)
    im.save(O+name+".png")
# knight frames: 4 cols x 3 rows
cw=K.width/4; rh=K.height/3
for r,nm in enumerate(["idle","walk","atk"]):
    for c in range(4):
        save(K,(int(c*cw)+5,int(r*rh)+5,int((c+1)*cw)-5,int((r+1)*rh)-5),f"k_{nm}{c}")
# find common scale: knight idle0 height -> 64
hs=[Image.open(O+f"k_{n}{c}.png").height for n in ["idle","walk","atk"] for c in range(4)]
print(hs)
S=64/ sorted(hs)[len(hs)//2]
for n in ["idle","walk","atk"]:
    for c in range(4):
        im=Image.open(O+f"k_{n}{c}.png"); im.resize((round(im.width*S),round(im.height*S)),Image.LANCZOS).save(O+f"k_{n}{c}.png")
GRAY=True
save(M,(60,230,310,420),"slime",h=26)
save(M,(340,150,610,470),"skel",h=60)
save(M,(620,200,920,410),"bat",h=30)
save(M,(930,200,1190,470),"goblin",h=48)
GRAY=False
items={"hp":(60,555,170,690),"mp":(205,555,315,690),"coin":(340,565,470,680),"chest":(485,560,620,685),"key":(635,560,760,690),"heart":(780,565,900,675),"shield":(930,555,1045,690),"staff":(1070,555,1200,690)}
for k,b in items.items(): save(M,b,k,h=28)
tiles={"grass":(40,40,140,145),"dirt":(1105,40,1208,145),"brick":(40,170,140,275),"water":(40,435,140,540),"lava":(870,435,970,540),"crate":(397,565,497,665),"spikes":(40,590,140,668)}
for k,b in tiles.items(): save(T,b,k,w=48,tile=True)
save(T,(40,350,260,410),"plat",h=14)
save(T,(995,560,1090,670),"door",h=64)
save(T,(660,570,705,655),"torch",h=32)
save(T,(870,690,975,785),"cloud",h=40)
save(T,(40,685,145,790),"tree",h=96)
save(T,(400,730,490,795),"bush",h=28)
