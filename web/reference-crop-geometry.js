const clamp=value=>Math.max(0,Math.min(1,value));
export function cropFromPoints(first,last){
 const [x0,y0]=first.map(clamp),[x1,y1]=last.map(clamp);
 return [Math.min(x0,x1),Math.min(y0,y1),Math.max(x0,x1),Math.max(y0,y1)];
}
export function validCrop(crop,width=1,height=1,minPixels=0){
 return Array.isArray(crop)&&crop.length===4&&crop.every(value=>Number.isFinite(value)&&value>=0&&value<=1)
  &&crop[0]<crop[2]&&crop[1]<crop[3]
  &&Math.round(crop[2]*width)-Math.round(crop[0]*width)>=minPixels
  &&Math.round(crop[3]*height)-Math.round(crop[1]*height)>=minPixels;
}
