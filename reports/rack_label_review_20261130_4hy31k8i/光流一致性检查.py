from pathlib import Path
import cv2,numpy as np,json,math
root=Path('/home/jing/project/Yolo-project')
imgs=root/'dataset/rack_pose/annotation_inputs/pilot_9eb898f6ce_preview/images'
labels=root/'dataset/rack_pose/annotations_labelme/practice'
files=sorted(imgs.glob('*.png'));src=json.loads((labels/(files[0].stem+'.json')).read_text())
points=[s for s in src['shapes'] if s['shape_type']=='point']; p0=np.array([x['points'][0] for x in points],np.float32).reshape(-1,1,2)
g0=cv2.imread(str(files[0]),cv2.IMREAD_GRAYSCALE); rows=[]
for f in files[1:]:
 gray=cv2.imread(str(f),cv2.IMREAD_GRAYSCALE)
 kwargs=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
 p1,st1,err1=cv2.calcOpticalFlowPyrLK(g0,gray,p0,None,**kwargs)
 pback,st2,err2=cv2.calcOpticalFlowPyrLK(gray,g0,p1,None,**kwargs)
 for i,s in enumerate(points):
  if not st1[i,0] or not st2[i,0]:
   rows.append({'image':f.name,'group':s['group_id'],'name':s['label'],'valid':False});continue
  fb=float(np.linalg.norm(pback[i,0]-p0[i,0]));drift=float(np.linalg.norm(p1[i,0]-p0[i,0]));rows.append({'image':f.name,'group':s['group_id'],'name':s['label'],'valid':math.isfinite(fb) and math.isfinite(drift) and fb<=1.0,'fb_error_px':round(fb,4),'tracked_motion_px':round(drift,4)})
valid=[r for r in rows if r['valid']];bad=[r for r in rows if not r['valid']]
print(json.dumps({'pair_count':len(rows),'valid_count':len(valid),'fb_limit_px':1.0,'motion_px':{'min':min(x['tracked_motion_px'] for x in valid) if valid else None,'max':max(x['tracked_motion_px'] for x in valid) if valid else None},'failed_points':bad[:25], 'data':rows},ensure_ascii=False))
