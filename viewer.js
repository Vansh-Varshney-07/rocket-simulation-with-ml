const $=id=>document.getElementById(id)
const actions=['Coast','Main','Left','Main + L','Right','Main + R']
const labels=['Offset','Height','Vx','Vy','Angle','Spin','Fuel']
const shapes={MLP:['Dense 256','Dense 128','Dense 64'], LSTM:['LSTM 64','LSTM 64'], GRU:['GRU 64','GRU 64'], Transformer:['Block 1','Block 2']}
flights.forEach((f,i)=>{
 const repeated=flights.some(other=>other!==f && f.model===other.model)
 $('model').add(new Option(f.model+' · '+f.backend+(repeated?' · '+f.seed+' / '+f.run:''),i))
})
for(let i=0;i<16;i++) $('scenario').add(new Option((i<8?'Test ':'Shift ')+(i%8+1),i))
let track,model,frame=0,request,last
const time=$('time')
const starts=Array.from($('scenario').options,option=>option.text)
function scene(k){
 const f=track[k], a=f[10]
 const fired=k+1<track.length && track[k+1][4]<f[4]
 const main=fired && a%2===1, side=fired && a>=2
 const X=p=>210+89*p[0],Y=p=>394-82*p[1]
 const path=track.slice(0,k+1).map(p=>X(p)+','+Y(p)).join(' ')
 const status=f[7]||actions[a]
 $('scene').innerHTML=`
 <defs><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" stroke="#cbd6e2" fill="none"/></pattern>
 <linearGradient id="skin"><stop stop-color="#a1acbb"/><stop offset=".35" stop-color="#f3f6fb"/><stop offset="1" stop-color="#a3afbe"/></linearGradient>
 <linearGradient id="fire" x2="0" y2="1"><stop stop-color="white"/><stop offset=".35" stop-color="#ffca4a"/><stop offset="1" stop-color="#ff612d"/></linearGradient></defs>
 <rect width="420" height="460" fill="url(#grid)"/>
 <path d="M210 35V407" stroke="#7091c6" stroke-dasharray="5 6"/>
 ${[0,1,2,3].map(n=>`<text x="13" y="${398-82*n}" font-size="12" fill="#506784">${n}</text><path d="M30 ${394-82*n}h390" stroke="#bccbdc"/>`).join('')}
 <rect y="394" width="420" height="66" fill="#d5dfe9"/>
 <path stroke="#34465f" stroke-width="6" d="M190 394h40"/><path d="M192 391h36" stroke="#f7ad2c" stroke-width="3"/>
 <polyline stroke="#3569df" stroke-width="2" fill="none" points="${path}"/>
 <g transform="translate(${X(f)} ${Y(f)}) rotate(${f[3]*180/Math.PI}) scale(.78)">
 ${main?`<path fill="url(#fire)" d="M-8 -11Q-10 5 0 ${22+k%4*4}Q10 5 8 -11Z"/><path fill="white" d="M-4 -10L0 9 4 -10Z"/>`:''}
 ${side?`<path transform="scale(${a<4?1:-1} 1)" fill="#ff8c2b" d="M13 -67L${35+k%3*4} -62 13 -57Z"/>`:''}
 <g stroke="#455064" stroke-width="1.3" stroke-linejoin="round">
 <path fill="#929ba9" d="M-10 -54L-31 -7V0L-8 -22H8L31 0V-17L10 -54Z"/>
 <rect x="-9" y="-54" width="18" height="40" fill="#b2692c"/>
 <path fill="#47546a" d="M-7 -17H7L10 -10H-10Z"/>
 <rect x="-10" y="-129" width="20" height="78" fill="url(#skin)"/>
 <path d="M-10 -129Q-6 -174 0 -177Q6 -174 10 -129Z" fill="#9ca7b7"/>
 <rect x="-10" y="-55" width="20" height="7" fill="#525d6c"/>
 <path d="M-10 -67H-15V-57H-10M10 -67H15V-57H10" fill="#737e8c"/>
 <circle cy="-108" r="7" fill="#f8c34e"/><path d="M-3 -108l5 -2 -1 5" fill="#795222" stroke="none"/></g>
 <text y="-29" text-anchor="middle" fill="white" font-size="7" font-weight="bold">AB</text></g>
 <text x="16" y="28" font-size="13" fill="#354a64">${f[7]?'Outcome':'Action'} · ${status}</text>
 <text x="402" y="28" text-anchor="end" font-family="monospace">${(k*.04).toFixed(2)} s</text>
 <text x="210" y="433" text-anchor="middle" fill="#4e617b" font-size="12" letter-spacing="2">LANDING PAD</text>`
 $('metrics').innerHTML=['Altitude','Vertical v','Fuel','Return'].map((s,i)=>`<div><small>${s}</small><strong>${[f[1].toFixed(2),f[2].toFixed(2),Math.round(f[4]*100)+'%',f[6].toFixed(2)][i]}</strong></div>`).join('')
}
function diagram(f){
 const [layers,value,choice]=f.slice(8), titles=['Input',...shapes[model.model],'Policy']
 const end=layers.length-1, x=i=>56+i*582/end,y=(i,j)=>69+j*52+(i===end?26:0)
 let wires='',nodes=''
 layers.forEach((layer,i)=>{
   nodes+=`<text x="${x(i)}" y="22" fill="#b8cbe4">${titles[i]}</text>`
   layer.forEach((v,j)=>{
     const cx=x(i),cy=y(i,j),out=i===end,selected=out&&j===choice
     const color=out?'#ffbe6e':v<0?'#ffa67f':'#70e5cc'
     if(i) layers[i-1].forEach((u,h)=>{
       const left=x(i-1)+31,right=cx-(out?60:31),mid=(left+right)/2
       wires+=`<path d="M${left} ${y(i-1,h)} C${mid} ${y(i-1,h)} ${mid} ${cy} ${right} ${cy}" stroke="${selected?'#ffbe6e':color}" opacity="${selected ? .6:.06+.29*Math.min(1,Math.abs(u*v))}" fill="none"/>`
     })
     const w=out?124:66
     nodes+=`<g transform="translate(${cx} ${cy})"><rect x="${-w/2}" y="-16" width="${w}" height="32" rx="7" fill="${selected?'#ffbe6e':'#192d45'}" stroke="${color}" stroke-opacity="${.25+.75*Math.min(1,Math.abs(v))}"/>
     ${i===0?`<text y="-20" font-size="11" fill="#abbfd9">${labels[j]}</text>`:''}
     <text y="5" fill="${selected?'#142038':color}">${out?actions[j]+' '+(v*100).toFixed(1)+'%':v.toFixed(3)}</text></g>`
   })
 })
 $('network').innerHTML=`<g font-size="13" font-family="Consolas,monospace" text-anchor="middle">${wires+nodes}</g>`
 $('legend').innerHTML=`<b>${actions[choice]} · ${(layers[end][choice]*100).toFixed(1)}%</b><small>Value ${value.toFixed(3)}</small><small>+ Teal / − Coral</small>`
}
function render(){
 const k=Math.floor(frame);time.value=k;$('count').textContent=(k*.04).toFixed(2)+' s · '+k+' / '+time.max
 scene(k);diagram(track[Math.min(k,track.length-2)])
}
function pause(){clearInterval(request);request=0;$('play').textContent=frame>=+time.max?'Replay':'▶ Play'}
function seek(n){frame=Math.min(+time.max,n);pause();render()}
function load(keep=false){
 model=flights[$('model').value];track=model.tracks[$('scenario').value];time.max=track.length-1
 starts.forEach((s,i)=>$('scenario').options[i].text=s+(model.tracks[i].at(-1)[7]==='Landed'?' ✓':''))
 $('run').textContent=model.step.toLocaleString()+' training steps · Seed '+model.seed
 $('shape').textContent=model.model+' / '+(model.model==='Transformer'?'4 heads · 64 wide':'16-frame window')
 const resume=Boolean(request)
 seek(keep && frame<+time.max?frame:0)
 if(resume)play()
}
function tick(){
 const now=performance.now()
 const before=Math.floor(frame)
 frame=Math.min(+time.max,frame+(now-last)*$('speed').value/40);last=now
 if(Math.floor(frame)!==before)render()
 if(frame>=+time.max)pause()
}
function play(){
 if(frame>=+time.max)seek(0)
 last=performance.now()
 $('play').textContent='Pause'
 request=setInterval(tick,20)
}
$('play').onclick=()=>request?pause():play()
$('next').onclick=()=>seek(Math.floor(frame)+1)
$('reset').onclick=()=>seek(0)
time.oninput=()=>{
 const resume=Boolean(request)
 seek(+time.value)
 if(resume && frame<+time.max)play()
}
$('model').onchange=()=>load(true)
$('scenario').onchange=()=>load()
load()

