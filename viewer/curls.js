// One perspective-unprojected Gaussian per sample per exposure. The packed movie carries
// synchronized color, relative inverse depth and alpha. Only its audio plays directly.
const $ = s => document.querySelector(s);
const canvas = $("canvas"), video = $("video"), slider = $("input");
const gl = canvas.getContext("webgl2", {alpha:true, antialias:false, depth:true});
const vertex = `#version 300 es
precision highp float;
uniform highp sampler2D movie;
uniform float stride, zoom, yaw, pitch;
uniform vec2 screen;
uniform bool showDepth, prepass;
flat out vec4 rgba;
flat out float span;
void main() {
  int width = int(1080.0/stride);
  vec2 px = (vec2(gl_VertexID%width, gl_VertexID/width) + 0.5)*stride;
  vec2 uv = px / vec2(1080,1920);
  if (zoom > 1.5 && uv.y > .272 + .59/zoom) {
    gl_Position=vec4(2,2,2,1); gl_PointSize=1.; return;
  }
  vec2 g = clamp(uv, vec2(0.002), vec2(.998)) * vec2(1.0/3.0,0.5) + vec2(2.0/3.0,0);
  float alpha = textureLod(movie,g+vec2(0,.5),0.).r;
  if (alpha < .04) { gl_Position=vec4(2,2,2,1); gl_PointSize=1.; return; }
  float d = textureLod(movie,g,0.).r;
  float focal = 1.22;
  float z = 0.185*(d-0.58);
  vec2 ray = (uv-.5)*vec2(.5625,-1.);
  vec3 point = vec3(ray*(focal-z)/focal,z);
  float cy=cos(yaw),sy=sin(yaw),cp=cos(pitch),sp=sin(pitch);
  vec3 p = vec3(cy*point.x-sy*point.z,point.y,sy*point.x+cy*point.z);
  p.yz = mat2(cp,sp,-sp,cp)*p.yz;
  float mag = focal/(focal-p.z);
  vec2 pos = p.xy*mag;
  pos.y -= .228*(1.-1./zoom);
  gl_Position = vec4(2.*pos*zoom*vec2(screen.y/screen.x,1.),-p.z*2.+(prepass?.018:0.),1.);
  float unit = screen.y/1920.*stride*zoom*mag*(focal-z)/focal;
  // Increase coverage at steep depth changes, e.g. under the chin on a small turn.
  vec2 delta = vec2(stride/3240.,0.);
  float slope = textureLod(movie,g+delta,0.).r-textureLod(movie,g-delta,0.).r;
  float stretch = clamp(1.-yaw*slope*178./stride, 1., 3.2);
  float sigma = sqrt(.4*unit*unit*stretch*stretch+.12);
  gl_PointSize = ceil(5.6*sigma);
  span = gl_PointSize/sigma;
  vec3 rgb = textureLod(movie, vec2(uv.x*2./3.,uv.y),0.).rgb;
  // The pale studio wall shows through the ringlets. Estimate its color on the
  // two open margins, then unmix only near-neutral highlights outside the face.
  vec3 bg = mix(textureLod(movie,vec2(.009,uv.y),0.).rgb,
                textureLod(movie,vec2(.657,uv.y),0.).rgb,uv.x);
  float wall = 1.-smoothstep(.04,.47,distance(rgb,bg));
  float outside = smoothstep(.14,.19,abs(uv.x-.5)) + 1.-smoothstep(.155,.214,uv.y);
  float hair = min(1.,outside)*(1.-smoothstep(.53,.60,uv.y));
  float coverage = 1.-hair*wall;
  rgb = clamp((rgb-(1.-coverage)*bg)/max(.12,coverage),0.,1.);
  alpha = min(alpha,coverage*coverage);
  rgba = vec4(showDepth ? mix(vec3(.07,.19,.26),vec3(1.,.84,.61),d) : rgb, alpha);
}`;
const fragment = `#version 300 es
precision highp float;
flat in vec4 rgba;
flat in float span;
uniform bool prepass;
out vec4 pixel;
void main() {
  vec2 diff = (gl_PointCoord-.5)*span;
  float w = dot(diff,diff);
  if (prepass && (w>2.5 || rgba.a<.75)) discard;
  float a = min(.996,rgba.a*1.25*exp(-.5*w));
  if (a < .004) discard;
  pixel = vec4(rgba.rgb*a,a);
}`;
function init() {
  if (!gl) throw Error("WebGL 2 required");
  const program = gl.createProgram();
  for (const [kind,src] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(kind);
    gl.shaderSource(shader,src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const u = name => gl.getUniformLocation(program,name);
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
  let zoom=1,yaw=0,pitch=0,last=-1,dirty=true,drag;
  const on = id => $(id).getAttribute("aria-pressed")==="true";
  const clamp = (n,a,b) => Math.max(a,Math.min(b,n));
  function draw(now) {
    requestAnimationFrame(draw);
    if (video.readyState < 2) return;
    const t = Math.round(video.currentTime*24);
    if (t===last && !dirty && !on("#look")) return;
    if (t!==last) {
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,video);
      slider.value=t;
      last=t;
    }
    dirty=false;
    if (on("#look")) yaw=.215*Math.sin(now*.0008);
    const stride = zoom > 1.45 || video.paused ? 1 : 2;
    const n = 1080*1920/stride**2;
    gl.uniform1f(u("stride"),stride);
    gl.uniform1f(u("yaw"),yaw);
    gl.uniform1f(u("pitch"),pitch);
    gl.uniform1f(u("zoom"),zoom);
    gl.uniform1i(u("showDepth"),+on("#mode"));
    gl.uniform2f(u("screen"),canvas.width,canvas.height);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    // A nearest-surface pass suppresses points revealed through the far silhouette.
    for (const front of [true,false]) {
      gl.colorMask(!front,!front,!front,!front);
      gl.depthMask(front);
      gl.uniform1i(u("prepass"),+front);
      if (front) gl.disable(gl.BLEND); else gl.enable(gl.BLEND);
      gl.drawArrays(gl.POINTS,0,n);
    }
    $("output").textContent = Math.min(t+1,169)+" / 169  ·  "+Math.round(yaw*180/Math.PI)+"°";
  }
  function resize() {
    const scale = Math.min(2,devicePixelRatio);
    canvas.width = Math.round(innerWidth*scale);
    canvas.height = Math.round(canvas.clientHeight*scale);
    gl.viewport(0,0,canvas.width,canvas.height);
    dirty=true;
  }
  resize();
  window.addEventListener("resize",resize);
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    $("#look").setAttribute("aria-pressed","false");
    drag=[e.clientX,e.clientY,yaw,pitch];
  };
  canvas.onpointermove=e=>{
    if (!drag) return;
    yaw=clamp(drag[2]-(e.clientX-drag[0])*.002,-.29,.29);
    pitch=clamp(drag[3]+(e.clientY-drag[1])*.002,-.14,.14);
    dirty=true;
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  canvas.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.002),1,3);dirty=true;};
  $("#play").onclick=()=>video.paused?video.play():video.pause();
  video.onplay=()=>{$("#play").textContent="Pause";dirty=true;};
  video.onpause=()=>{$("#play").textContent="Play";dirty=true;};
  slider.oninput=()=>{video.pause();video.currentTime=+slider.value/24;};
  video.onseeked=()=>{last=-1;dirty=true;};
  $("#face").onclick=()=>{zoom=zoom>1.5?1:2.22;dirty=true;};
  for (const k of ["#mode","#look"]) $(k).onclick=()=>{$(k).setAttribute("aria-pressed",String(!on(k)));dirty=true;};
  $("#reset").onclick=()=>{
    zoom=1; yaw=pitch=0;dirty=true;
    for(const k of ["#look","#mode"]) $(k).setAttribute("aria-pressed","false");
  };
  video.onerror=()=>{$("output").textContent="Missing curls-4d.mp4";};
  requestAnimationFrame(draw);
}
try {init();} catch(e) { $("output").textContent=e.message;console.error(e); }
