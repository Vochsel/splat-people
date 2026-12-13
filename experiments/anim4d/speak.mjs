import {experimental_generateVideo as generateVideo} from "ai"
import {writeFileSync,existsSync} from "node:fs"
const out = process.argv[2] || "out/lab/curls-speaks.mp4"
const reference = process.env.REFERENCE_URL
if (!reference || new URL(reference).protocol !== "https:") throw new Error("Set REFERENCE_URL to a hosted PNG")
if(existsSync(out)) throw new Error("Video exists")
const prompt = 'One continuous live action studio take. The adult woman in Image 1, same facial structure, individual freckles, brown eyes, full dark curls and teal knitted cardigan. Portrait orientation, locked camera at eye level, centered medium shot from the waist up, all of her hair in frame with room above it. Simple evenly lit warm grey backdrop. The whole face is in crisp natural focus, soft side window light with small real eye reflections and gentle changing sheen. She looks straight into the lens, smiles slightly, and says in a warm casual Australian English voice, exactly: “Voxel’s been working on Gaussian splats. See these curls? Try getting every single one to move.” On “these curls” she tilts her head a little to her left and back, letting the curls bounce and settle. Natural blinks, modest expression, shoulders move slightly, hands stay low. Hold her amused smile for a beat. Record clean dry synchronized speech only. No music, no captions or text, no cuts, no camera movement, no skin smoothing or effects.'
try {
 const {videos} = await generateVideo({model:"alibaba/happywan-prime",prompt,
   inputReferences:[{data:reference,mediaType:"image/png"}],
   duration:7,aspectRatio:"9:16",resolution:"1080x1920",generateAudio:true,maxRetries:0,
   poll:{intervalMs:8000,timeoutMs:900000}})
 writeFileSync(out,videos[0].uint8Array,{flag:"wx"})
 writeFileSync(out+".txt",prompt)
 console.log("Saved", videos[0].uint8Array.length)
} catch (e) {console.error(String(e.message).replace(/[A-Za-z0-9+/=_-]{55,}/g,"[omitted]").slice(0,500));process.exitCode=1}
