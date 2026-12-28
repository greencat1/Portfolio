/** YOLO11 5-category raw detection output -> original frame coordinates. */
export function iou(a,b) {
  const x1=Math.max(a.x1,b.x1),y1=Math.max(a.y1,b.y1);
  const x2=Math.min(a.x2,b.x2),y2=Math.min(a.y2,b.y2);
  const inter=Math.max(0,x2-x1)*Math.max(0,y2-y1);
  return inter / Math.max(1e-9,(a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-inter);
}
export function nms(items,threshold=0.45,maxDetections=16) {
  const ordered=[...items].sort((a,b)=>b.yolo_confidence-a.yolo_confidence);
  const kept=[];
  for(const item of ordered){
    if (kept.every(other => item.category_id!==other.category_id || iou(item,other)<threshold)) {
      kept.push(item);
      if(kept.length>=maxDetections)break;
    }
  }
  return kept;
}

/** Supported outputs:
 * YOLO11 detection raw [1, 9, N] / [1, N, 9] where 9 = xywh + 5 classes.
 * Optional NMS-enabled [1, N, 6] with xyxy/conf/class.
 */
export function decodeYolo(output, w, h, size=640, conf=0.5, maxDetections=16){
  const dims=output.dims, data=output.data;
  if(!dims || !data || dims.length!==3 || dims[0]!==1){
    throw new Error('Unexpected YOLO output dimensions: '+JSON.stringify(dims));
  }
  const scale=Math.min(size/w,size/h);
  const padX=(size-w*scale)/2, padY=(size-h*scale)/2;
  const out=[];
  const rowSize=dims[2];
  const isChannelsFirst=dims[1]===9 && dims[2]!==9;
  const isChannelsLast=dims[2]===9;
  const isNms=dims[2]===6;
  if(!isChannelsFirst && !isChannelsLast && !isNms){
    throw new Error('Unsupported YOLO output: '+JSON.stringify(dims)+'; expected [1,9,N], [1,N,9] or [1,N,6]');
  }
  const count=isChannelsFirst?dims[2]:dims[1];
  function get(i,j){return isChannelsFirst ? data[j*count+i] : data[i*rowSize+j];}
  for(let i=0;i<count;i++){
    let x1,y1,x2,y2,score,category;
    if(isNms){
      x1=get(i,0);y1=get(i,1);x2=get(i,2);y2=get(i,3);
      score=get(i,4);category=Math.round(get(i,5));
    } else {
      const cx=get(i,0),cy=get(i,1),bw=get(i,2),bh=get(i,3);
      x1=cx-bw/2;y1=cy-bh/2;x2=cx+bw/2;y2=cy+bh/2;
      score=-Infinity;category=-1;
      for(let cat=0;cat<5;cat++) {
        const s=get(i,4+cat);if(s>score){score=s;category=cat;}
      }
    }
    if(!Number.isFinite(score)||score<conf||category<0||category>4)continue;
    const unpad=(x,y)=>[(x-padX)/scale,(y-padY)/scale];
    [x1,y1]=unpad(x1,y1);[x2,y2]=unpad(x2,y2);
    x1=Math.max(0,Math.min(w,x1));x2=Math.max(0,Math.min(w,x2));
    y1=Math.max(0,Math.min(h,y1));y2=Math.max(0,Math.min(h,y2));
    if(x2<=x1||y2<=y1)continue;
    out.push({x1,y1,x2,y2,category_id:category,yolo_confidence:score});
  }
  return nms(out,0.45,maxDetections);
}
