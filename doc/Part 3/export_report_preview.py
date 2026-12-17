"""Render the separate generated draft, never the manually edited report."""
from html.parser import HTMLParser
from pathlib import Path
import base64
import io
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageFont


class Content(HTMLParser):
    def __init__(self):
        super().__init__();self.items=[];self.body=False;self.tag=None;self.text=[];self.table=None;self.row=[]
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if tag=='body':self.body=True
        if not self.body:return
        if tag=='div' and a.get('class')=='pagebreak':self.items.append(('break',None))
        if tag=='img':self.items.append(('image',base64.b64decode(a['src'].split(',',1)[1])))
        if tag=='table':self.table=[]
        if tag=='tr':self.row=[]
        if tag in ['h1','h2','h3','p','pre','td','th']:
            self.tag=tag;self.text=[]
    def handle_data(self,data):
        if self.body and self.tag:self.text.append(data)
    def handle_endtag(self,tag):
        if tag==self.tag:
            text=''.join(self.text)
            if tag in ['td','th']:self.row.append(text)
            else:self.items.append((tag,text))
            self.tag=None;self.text=[]
        if tag=='tr' and self.table is not None:self.table.append(self.row)
        if tag=='table':self.items.append(('table',self.table));self.table=None
        if tag=='body':self.body=False


root=Path(__file__).resolve().parent/'generated_draft'
parser=Content();parser.feed((root/'Part3_draft_preview.html').read_text(encoding='utf-8'))
output=root/'Part3_draft_preview.pdf'
left,right,top,bottom=64.,562.,736.,54.
width=right-left
fig=None;ax=None;y=top;page=0
with PdfPages(output,metadata={'Title':'CPEN 502 Part 3 — Working draft','Author':'Navraj Singh Kambo'}) as pdf:
    def newpage():
        global fig,ax,y,page
        if fig is not None:
            if page in (3, 8):fig.savefig(root/'report_figures'/f'preview_page_{page}.png',dpi=120)
            pdf.savefig(fig);plt.close(fig)
        fig=plt.figure(figsize=(8.5,11));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,612),ylim=(0,792));ax.axis('off')
        page+=1;y=top
        ax.text(left,763,'CPEN 502 · Assignment #3 · Working draft',fontsize=8,color='#555',va='top')
        ax.text(right,30,str(page),fontsize=9,ha='right')
    def need(height):
        if y-height<bottom:newpage()
    def lines(text,size=12,bold=False,mono=False,gap=7):
        global y
        line_height=8.7 if mono else size*1.22
        cols=103 if mono else (90 if size<=12 else 76)
        font=ImageFont.truetype(findfont(FontProperties(family='DejaVu Sans Mono' if mono else 'DejaVu Serif',
                                weight='bold' if bold else 'normal')),size=size*10)
        wrapped=[]
        for original in text.splitlines() or ['']:
            if mono:
                wrapped.extend(textwrap.wrap(original,width=cols,replace_whitespace=False,
                    drop_whitespace=False,expand_tabs=True,tabsize=4) or [''])
            else:
                line=''
                for word in original.split():
                    candidate=(line+' '+word).strip()
                    if line and font.getlength(candidate)/10>width:
                        wrapped.append(line);line=''
                    while font.getlength(word)/10>width:
                        lo,hi=1,len(word)
                        while lo<hi:
                            mid=(lo+hi+1)//2
                            if font.getlength(word[:mid])/10<=width:lo=mid
                            else:hi=mid-1
                        wrapped.append(word[:lo]);word=word[lo:]
                    line=(line+' '+word).strip()
                wrapped.append(line)
        fitted=[]
        for line in wrapped:
            while font.getlength(line)/10 > width:
                end=len(line)-1
                while font.getlength(line[:end])/10 > width:end-=1
                if not mono and ' ' in line[:end]:end=line.rfind(' ',0,end)
                fitted.append(line[:end]);line=line[end:] if mono else line[end:].lstrip()
            fitted.append(line)
        wrapped=fitted
        if bold:need(line_height*min(3,len(wrapped))+25)
        for line in wrapped:
            need(line_height)
            ax.text(left,y,line,fontsize=size,fontfamily='DejaVu Sans Mono' if mono else 'DejaVu Serif',
                    fontweight='bold' if bold else 'normal',va='top')
            y-=line_height
        y-=gap
    def draw_table(rows):
        global y
        n=len(rows[0]);cw=width/n
        def draw_row(row,header=False):
            global y
            cells=[textwrap.wrap(cell,max(12,int(cw/4.8))) or [''] for cell in row]
            rh=12*max(map(len,cells))+10
            if y-rh<bottom:
                newpage()
                if not header:draw_row(rows[0],True)
            for i,cell in enumerate(cells):
                ax.add_patch(Rectangle((left+i*cw,y-rh),cw,rh,facecolor='#e8eef4' if header else 'white',edgecolor='#777',lw=.5))
                for j,line in enumerate(cell):
                    ax.text(left+i*cw+4,y-5-j*12,line,fontsize=9,fontfamily='DejaVu Serif',va='top',fontweight='bold' if header else 'normal')
            y-=rh
        for i,row in enumerate(rows):draw_row(row,i==0)
        y-=10
    newpage()
    for tag,data in parser.items:
        if tag=='break':
            if y<top:newpage()
        elif tag=='image':
            im=Image.open(io.BytesIO(data));height=min(width*im.height/im.width,510)
            iw=height*im.width/im.height
            need(height+32)
            ax.imshow(im,extent=(left+(width-iw)/2,left+(width+iw)/2,y-height,y),aspect='auto');y-=height+6
        elif tag=='table':draw_table(data)
        elif tag=='pre':lines(data,8,mono=True,gap=8)
        elif tag in ['h1','h2','h3']:lines(data,{'h1':16,'h2':14,'h3':12}[tag],bold=True,gap=10)
        elif tag=='p':lines(data,10 if data.startswith(('Figure ','Table ')) else 12)
    pdf.savefig(fig);plt.close(fig)
print('PDF:',output,'PAGES:',page,'BYTES:',output.stat().st_size)
