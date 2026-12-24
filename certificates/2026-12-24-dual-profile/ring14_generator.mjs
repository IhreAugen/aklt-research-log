
const generate =
(N=14,m=68)=>{
const p=Array.from({length:N+1},(_,i)=>3**i),lab=new Int32Array(p[N]),rep=[],len=[];
for(let s=0;s<p[N];s++){if(lab[s])continue;let mag=0;for(let t=s;t;t=(t/3)|0)mag+=t%3;if(mag!==N)continue;
let cyc=[],t=s;do{cyc.push(t);t=((t/3)|0)+p[N-1]*(t%3)}while(t!==s);
if(cyc.length%2){for(let v of cyc)lab[v]=-2147483648;continue}
rep.push(s);len.push(cyc.length);for(let j=0;j<cyc.length;j++)lab[cyc[j]]=(j%2?-1:1)*rep.length;}
const n=rep.length, ix=[],co=[],ptr=[0],sc=len.map(Math.sqrt);
function bond(s,a,f){let b=(a+1)%N,x=((s/p[a])|0)%3,y=((s/p[b])|0)%3;let u=x+y;for(let v=Math.max(0,u-2);v<=Math.min(2,u);v++)f(s+(v-x)*(p[a]-p[b]),u===0||u===4?6:u===1||u===3?3:(x===1?2:1)*(v===1?2:1))}
for(let i=0;i<n;i++){let row=new Map(),s=rep[i];for(let a=0;a<N;a++)bond(s,a,(t,c)=>{let j=lab[t];if(!j)throw Error("sector");if(j!==-2147483648){let jj=Math.abs(j)-1;row.set(jj,(row.get(jj)??0)+Math.sign(j)*c)}});
for(const [j,v] of row)if(v){ix.push(j);co.push(v)}ptr.push(ix.length);}
const ids=Int32Array.from(ix), cs=Int8Array.from(co), ps=Int32Array.from(ptr), ws=Float64Array.from(cs,(v,k)=>v/sc[ids[k]]);
const dot=(x,y)=>{let z=0;for(let i=0;i<n;i++)z+=x[i]*y[i];return z};
const mul=(x)=>{let y=new Float64Array(n);for(let i=0;i<n;i++){let v=0;for(let k=ps[i];k<ps[i+1];k++)v+=ws[k]*x[ids[k]];y[i]=v*sc[i]}return y};
let seed=20261223,v=Float64Array.from({length:n},()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/2**32-.5}),norm=Math.sqrt(dot(v,v));v=v.map(x=>x/norm);
let V=[],A=[],B=[];
for(let j=0;j<m;j++){V.push(v);let u=mul(v);A.push(dot(v,u));for(let i=0;i<n;i++)u[i]-=A[j]*v[i]+(j?B[j-1]*V[j-1][i]:0);
let b=Math.sqrt(dot(u,u));B.push(b);v=u.map(x=>x/b)}
function cnt(t){let d=A[0]-t,k=+(d<0);for(let i=1;i<m;i++){d=A[i]-t-B[i-1]**2/d;k+=+(d<0)}return k}
let lo=-1,hi=6*N;for(let j=0;j<55;j++){let t=(lo+hi)/2;if(cnt(t))hi=t;else lo=t}
let t=lo-1e-8,d=[A[0]-t],f=[1];for(let j=1;j<m;j++){let l=B[j-1]/d[j-1];d[j]=A[j]-t-l*B[j-1];f[j]=-l*f[j-1]}
let g=Array(m).fill(0);for(let j=m-1;j>=0;j--)g[j]=(f[j]-(j+1<m?B[j]*g[j+1]:0))/d[j];
let gn=Math.hypot(...g);g=g.map(x=>x/gn);let u=new Float64Array(n);for(let j=0;j<m;j++)for(let i=0;i<n;i++)u[i]+=V[j][i]*g[j];
const z=Int32Array.from(u,(v,i)=>Math.round(v/sc[i]*1e7));
let H1=0n,H2=0n,S=0n,O=0n;
for(let i=0;i<n;i++){let h=0,om=0;for(let k=ps[i];k<ps[i+1];k++)h+=cs[k]*z[ids[k]];
for(let a=0;a<N/2;a++)bond(rep[i],a,(s,c)=>bond(s,a+N/2,(t,d)=>{let j=lab[t];if(j!==-2147483648)om+=c*d*Math.sign(j)*z[Math.abs(j)-1]}));
const l=BigInt(len[i]),b=BigInt(z[i]),r=BigInt(h);H1+=l*b*r;H2+=l*r*r;S+=l*b*b;O+=2n*l*b*BigInt(om);}
return {n,nnz:ids.length,H1:String(H1),H2:String(H2),O:String(O),S:String(S),energy:Number(H1)/Number(6n*S),cap:Number(H2-O)/Number(6n*H1),strict35p004:(H2-O)*1000000n<350040n*6n*H1, vector:Array.from(z)};
};
const {vector, ...result} = generate();
if (result.S !== "99999989206224" || result.H1 !== "210074218513656" || result.H2 !== "441311862167932" || result.O !== "120559768") throw Error("Ring moments differ from the archived witness");
console.log(result);

import fs from 'node:fs';
fs.writeFileSync(new URL('vector.json',import.meta.url),JSON.stringify(vector));
