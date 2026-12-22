// node score.mjs [post.txt]  Checks the length and scores a post on the 10,000 MNIST test digits.
// It runs the code in the file, so read an entry before you score it.
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {availableParallelism} from 'node:os'
import {Worker,isMainThread,workerData,parentPort} from 'node:worker_threads'

const file=process.argv[2]||new URL('post.txt',import.meta.url).pathname
const post=isMainThread?readFileSync(file,'utf8').trim():workerData.post

if(isMainThread){
  let n=0
  for(const c of post.normalize('NFC')){const p=c.codePointAt();n+=p<4352||p>=8192&&p<8206||p>=8208&&p<8224||p>=8242&&p<8248?1:2}
  console.log(`${n} characters by X's count${n>280?', which is too long':''}`)
  if(/(^|[^a-z0-9@$#.])[a-z0-9]+\.(map|at|id|name|target|sort|data)\b/i.test(post))console.log('warning: X may turn something like "x.map" into a link and count it as 23. Paste it into the composer to check.')
  const T=Math.min(availableParallelism(),16),right=Array(10).fill(0),total=Array(10).fill(0)
  await Promise.all(Array.from({length:T},(_,t)=>new Promise((y,no)=>new Worker(new URL(import.meta.url),{workerData:{post,t,T}}).on('error',no).on('message',m=>{m.right.forEach((v,k)=>right[k]+=v);m.total.forEach((v,k)=>total[k]+=v);y()}))))
  const sum=right.reduce((a,b)=>a+b)
  console.log(`${sum} of 10000 right: ${(sum/100).toFixed(2)}%`)
  right.forEach((v,k)=>console.log(`  ${k}  ${(v/total[k]*100).toFixed(1)}%`))
}else{
  const f=(0,eval)(post)??globalThis.f,d=gunzipSync(readFileSync(new URL('t10k.bin.gz',import.meta.url)))
  const right=Array(10).fill(0),total=Array(10).fill(0)
  for(let i=workerData.t;i<10000;i+=workerData.T){total[d[i]]++;if(f([...d.subarray(10000+i*784,10784+i*784)])===d[i])right[d[i]]++}
  parentPort.postMessage({right,total})
}
