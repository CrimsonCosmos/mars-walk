from PIL import Image, ImageDraw
import sys
names=['north','west','south','east','ground','mesa','vista']
w,h=800,500
im=Image.new('RGB',(w*2,h*4),'black')
for i,n in enumerate(names):
    t=Image.open(f'shots/tour/{n}.png').resize((w,h),Image.LANCZOS)
    im.paste(t,((i%2)*w,(i//2)*h)); ImageDraw.Draw(im).text(((i%2)*w+8,(i//2)*h+8),n,fill='white')
im.save('shots/sheet.png')
