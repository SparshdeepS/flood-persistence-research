"""Build the camera-ready plot from already archived tables, from the repository root.
ReportLab leaves Helvetica unembedded, which IEEE rejects. Embed it afterward:
gs -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 -dAutoRotatePages=/None -sOutputFile=out.pdf -c '<< /NeverEmbed [ ] /EmbedAllFonts true >> setdistillerparams' -f figures/forecast_intervals.pdf
Then replace figures/forecast_intervals.pdf with out.pdf.
"""
import json,csv
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from pathlib import Path
model='random_forest_water_flag'
a={r['stratum']:r for r in csv.DictReader(open('results/tidal_analysis.csv')) if r['model']==model}
b=json.load(open('results/final_2026.json'))['models'][model]
c=canvas.Canvas('figures/forecast_intervals.pdf',pagesize=(260,145),invariant=True)
c.setTitle('Combined forest AUC by year and sensor type')
ink='#142E40';secondary='#435566';blue='#116999';rust='#AB4518'
def label(x,y,t,size=8,col=ink,bold=False,right=False):
 c.setFillColor(HexColor(col)); c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
 (c.drawRightString if right else c.drawString)(x,y,t)
def X(n): return 90+(n-.3)*201
def rule(x,y,xx,yy,col,w=.55):
 c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,y,xx,yy)
label(2,134,'Sensor type',8,ink,1);label(62,134,'Year',8,ink,1);label(90,134,'AUC and 95% interval',8,ink,1);label(258,134,'AUC',8,ink,1,1)
rule(2,129,258,129,secondary)
for v in [.3,.4,.5,.6,.7,.8,.9]:
 if v==.5:c.setDash(2,2)
 rule(X(v),16,X(v),128,'#526675' if v==.5 else '#DFE7EB',.85 if v==.5 else .4);c.setDash()
 label(X(v)-5.5,4,f'{v:.1f}',7.5,secondary)
for j,(k,title) in enumerate([('all','All sites'),('tidal','Tidal'),('non-tidal','Non-tidal')]):
 y0=115-j*38
 label(2,y0-6,title,8.6,ink,1)
 for year,y,col in [(2025,y0,blue),(2026,y0-14,rust)]:
  if year==2025:v,l,h=[float(a[k][t]) for t in ['roc_auc','roc_auc_twoway_lo','roc_auc_twoway_hi']]
  else:v=b[k]['roc_auc'];l,h=b['intervals'][k+'_roc_auc_twoway']
  label(62,y-2.6,str(year),8,col,year==2026);label(258,y-2.6,f'{v:.3f}',8.3,col,year==2026,1)
  rule(X(l),y,X(h),y,col,1.25)
  for t in [l,h]:rule(X(t),y-2,X(t),y+2,col,1)
  c.setFillColor(HexColor(col))
  if year==2025:c.circle(X(v),y,2.65,fill=1,stroke=0)
  else:c.rect(X(v)-2.6,y-2.6,5.2,5.2,fill=1,stroke=0)
 if j<2:rule(2,y0-26,258,y0-26,'#D4DEE3')
c.save()
