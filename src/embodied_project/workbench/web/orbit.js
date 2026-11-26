/** Draw the recorded collision meshes locally. Only changing the time needs a new set of poses. */
const vertexSource = `
attribute vec3 position, normal, color;
uniform mat4 pose;
uniform vec3 right, up, towards, origin;
uniform vec2 scale;
uniform float lit;
varying vec3 shade;
void main() {
  vec3 world = (pose * vec4(position, 1.0)).xyz - origin;
  gl_Position = vec4(dot(world, right) * scale.x, dot(world, up) * scale.y,
                     -dot(world, towards) * 0.5, 1.0);
  float light = abs(dot(mat3(pose) * normal, vec3(0.25, -0.45, 0.85)));
  shade = color * mix(1.0, 0.55 + 0.45 * light, lit);
}`;
const fragmentSource = `
precision mediump float;
varying vec3 shade;
void main() { gl_FragColor = vec4(shade, 1.0); }`;
const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const issue = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw Error(issue);
  }
  return shader;
}

function triangleNormal(a, b, c) {
  const x = b.map((v,i) => v-a[i]), y = c.map((v,i) => v-a[i]);
  const n = [x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]];
  const length = Math.hypot(...n) || 1;
  return n.map(v => v/length);
}

function vertexBuffer(mesh) {
  const vertices = [], groups = [];
  const boardColors = [[250,249,244], [226,236,228], [51,55,56]];
  for (const [i, [x0,x1,y0,y1]] of mesh.rectangles.entries()) {
    const color = boardColors[Math.min(2,i)].map(v => v/255);
    for (const point of [[x0,y0],[x1,y0],[x1,y1], [x0,y0],[x1,y1],[x0,y1]]) {
      vertices.push(...point, 0, 0,0,1, ...color);
    }
  }
  const boardCount = vertices.length / 9;
  const bodies = new Map();
  for (const [i, triangle] of mesh.faces.entries()) {
    const body = mesh.owners[triangle[0]];
    if (!bodies.has(body)) bodies.set(body, []);
    bodies.get(body).push(i);
  }
  for (const [body, faces] of bodies) {
    const first = vertices.length / 9;
    for (const index of faces) {
      const points = mesh.faces[index].map(v => mesh.vertices[v]);
      const normal = triangleNormal(...points), color = mesh.colors[index].map(v => v/255);
      for (const point of points) vertices.push(...point, ...normal, ...color);
    }
    groups.push({body, first, count: faces.length*3});
  }
  return {data: new Float32Array(vertices), groups, boardCount};
}

export class OrbitView {
  constructor(canvas, mesh) {
    const gl = canvas.getContext("webgl", {alpha:false, antialias:true, depth:true});
    if (!gl) throw Error("WebGL unavailable");
    this.canvas = canvas;
    this.gl = gl;
    this.mesh = mesh;
    this.frame = -1;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
      const shader = compile(gl, type, source);
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.program = program;
    this.uniform = Object.fromEntries(["pose","right","up","towards","origin","scale","lit"]
      .map(name => [name, gl.getUniformLocation(program, name)]));
    const {data, groups, boardCount} = vertexBuffer(mesh);
    this.groups = groups;
    this.boardCount = boardCount;
    this.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    for (const [i, name] of ["position","normal","color"].entries()) {
      const location = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, 3, gl.FLOAT, false, 36, i*12);
    }
    gl.clearColor(238/255, 242/255, 243/255, 1);
    gl.uniform3fv(this.uniform.origin, mesh.origin);
    canvas.width = 640;
    canvas.height = 420;
    canvas.setAttribute("role","img");
    canvas.setAttribute("aria-label","可旋转的三维仿真场景");
  }

  setFrame(index, transforms) {
    if (this.groups.some(g => g.body*16+16 > transforms.length)) throw Error("场景位姿缺失");
    this.frame = index;
    this.poses = transforms;
  }

  draw({az, el, zoom}) {
    const gl = this.gl, u = this.uniform;
    if (!this.poses || gl.isContextLost()) return false;
    const a = az*Math.PI/180, e = el*Math.PI/180;
    const ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.uniform3f(u.right, -sa, ca, 0);
    gl.uniform3f(u.up, -ca*se, -sa*se, ce);
    gl.uniform3f(u.towards, ca*ce, sa*ce, se);
    gl.uniform2f(u.scale, 2*this.mesh.scale*zoom/640, 2*this.mesh.scale*zoom/420);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    // The taped regions are coplanar markings with a fixed paint order.
    gl.disable(gl.DEPTH_TEST);
    gl.uniform1f(u.lit, 0);
    gl.uniformMatrix4fv(u.pose, false, identity);
    gl.drawArrays(gl.TRIANGLES, 0, this.boardCount);
    gl.enable(gl.DEPTH_TEST);
    gl.uniform1f(u.lit, 1);
    for (const {body, first, count} of this.groups) {
      gl.uniformMatrix4fv(u.pose, false, this.poses.subarray(body*16, body*16+16));
      gl.drawArrays(gl.TRIANGLES, first, count);
    }
    return true;
  }

  close() {
    this.gl.deleteBuffer(this.buffer);
    this.gl.deleteProgram(this.program);
    this.gl.getExtension("WEBGL_lose_context")?.loseContext();
  }
}
