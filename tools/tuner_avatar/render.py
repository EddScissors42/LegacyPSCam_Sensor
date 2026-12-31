"""Hidden OpenGL renderer: many shadow-mapped lights added up in a float buffer = soft shadows, occlusion and antialiasing."""

import numpy as np, math
from PySide6.QtGui import QOpenGLContext, QOffscreenSurface, QSurfaceFormat, QMatrix4x4, QVector3D, QImage
from PySide6.QtOpenGL import (
    QOpenGLFramebufferObject as FBO,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShaderProgram,
    QOpenGLShader,
    QOpenGLBuffer,
    QOpenGLVertexArrayObject,
)
from shiboken6 import VoidPtr

VS0 = """#version 330 core
layout(location=0) in vec3 p; uniform mat4 M; void main(){gl_Position=M*vec4(p,1);}"""
FS0 = """#version 330 core
out vec4 o; void main(){o=vec4(gl_FragCoord.z,0,0,1);}"""
VS = """#version 330 core
layout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec3 c; layout(location=3) in vec3 q; uniform mat4 M,LM; out vec3 P,N,C,Q; out vec4 S; void main(){P=p;N=n;C=c;Q=q;S=LM*vec4(p,1);gl_Position=M*vec4(p,1);}"""
FS = """#version 330 core
in vec3 P,N,C,Q; in vec4 S; out vec4 o; uniform vec3 L,K,E; uniform sampler2D sh; uniform float bias,mode,cov; uniform vec3 amb;
void main(){ vec3 n=normalize(N),v=normalize(E-P); if(dot(n,v)<0.0&&mode<0.5) n=-n; float nl=dot(n,L); vec3 s=S.xyz/S.w*.5+.5; float vis=1.0;
 if(s.x>0.0&&s.x<1.0&&s.y>0.0&&s.y<1.0){float d=texture(sh,s.xy).r; vis=(s.z-bias*(1.0+2.0*(1.0-clamp(nl,0.0,1.0)))>d)?0.0:1.0;}
 if(mode>0.5){ float e=max(L.y,0.0); o=vec4(K*e*vis,0); o.a=dot(K,vec3(.333))*e; o.rgb=vec3(dot(K,vec3(.333))*e*vis); return; }
 float w=Q.z, d=max((nl+w)/(1.0+w),0.0); vec3 h=normalize(L+v); float g=exp2(Q.y*9.0+1.0); float fr=pow(1.0-max(dot(n,v),0.0),5.0); float sp=Q.x*(g+8.0)/25.0*pow(max(dot(n,h),0.0),g)*(1.0+4.0*fr)*step(0.0,nl);
 float vv=mix(vis,1.0,0.0); o=vec4(K*(C*d+sp*max(nl,0.0))*vv+cov*(amb*C),cov); }"""
VR = """#version 330 core
layout(location=0) in vec3 p; out vec2 u; void main(){u=p.xy*.5+.5;gl_Position=vec4(p,1);}"""
FR = """#version 330 core
in vec2 u; out vec4 o; uniform sampler2D t; uniform float ex,mode;
vec3 tm(vec3 x){ x*=ex; x=(x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); return pow(clamp(x,0.0,1.0),vec3(1.0/2.2)); }
void main(){ vec4 c=texture(t,u); if(mode>0.5){ o=vec4(0,0,0,clamp(1.0-c.r/max(c.a,1e-5),0.0,1.0)); return; } float a=clamp(c.a,0.0,1.0); vec3 k=a>1e-4?tm(c.rgb/a):vec3(0); o=vec4(k*a,a); }"""


def q4(m):
    return QMatrix4x4(*[float(x) for x in np.asarray(m).ravel()])


def look(e, t, up=(0, 1, 0)):
    e, t = np.asarray(e, float), np.asarray(t, float)
    f = t - e
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[:3, 3] = -m[:3, :3] @ e
    return m


def persp(fov, asp, n=0.5, f=40.0):
    t = 1 / math.tan(math.radians(fov) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = t / asp
    m[1, 1] = t
    m[2, 2] = (f + n) / (n - f)
    m[2, 3] = 2 * f * n / (n - f)
    m[3, 2] = -1
    return m


def ortho(r, n, f):
    m = np.eye(4)
    m[0, 0] = m[1, 1] = 1 / r
    m[2, 2] = -2 / (f - n)
    m[2, 3] = -(f + n) / (f - n)
    return m


class Mesh:
    def __init__(s, g, P, N, C, Q, F):
        s.g = g
        s.n = len(F) * 3
        s.vao = QOpenGLVertexArrayObject()
        s.vao.create()
        s.vao.bind()
        s.v = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        s.v.create()
        s.v.setUsagePattern(QOpenGLBuffer.UsagePattern.DynamicDraw)
        s.v.bind()
        s.st = np.c_[C, Q].astype(np.float32)
        s.k = len(P)
        s.v.allocate(np.c_[P, N, s.st].astype(np.float32).tobytes(), s.k * 48)
        g.m.bind()
        for i in range(4):
            g.m.enableAttributeArray(i)
            g.m.setAttributeBuffer(i, 0x1406, i * 12, 3, 48)
        s.i = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        s.i.create()
        s.i.bind()
        b = np.asarray(F, np.uint32).tobytes()
        s.i.allocate(b, len(b))
        s.vao.release()

    def update(s, P, N):
        s.v.bind()
        s.v.write(0, np.c_[P, N, s.st].astype(np.float32).tobytes(), s.k * 48)
        s.v.release()

    def draw(s):
        s.vao.bind()
        s.g.f.glDrawElements(4, s.n, 0x1405, VoidPtr(0))
        s.vao.release()


class GL:
    def __init__(s, W, H, SM=2048):
        f = QSurfaceFormat()
        f.setVersion(3, 3)
        f.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        f.setDepthBufferSize(24)
        s.c = QOpenGLContext()
        s.c.setFormat(f)
        assert s.c.create()
        s.s = QOffscreenSurface()
        s.s.setFormat(s.c.format())
        s.s.create()
        s.c.makeCurrent(s.s)
        s.f = s.c.functions()
        s.W, s.H, s.SM = W, H, SM

        def prog(a, b):
            p = QOpenGLShaderProgram()
            assert p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, a), p.log()
            assert p.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, b), p.log()
            assert p.link(), p.log()
            return p

        s.d, s.m, s.r = prog(VS0, FS0), prog(VS, FS), prog(VR, FR)

        def fbo(w, h, i, dep=True):
            q = QOpenGLFramebufferObjectFormat()
            q.setInternalTextureFormat(i)
            q.setAttachment(FBO.Attachment.Depth if dep else FBO.Attachment.NoAttachment)
            return FBO(w, h, q)

        s.sh = fbo(SM, SM, 0x822E)
        s.acc = fbo(W, H, 0x8814)
        s.out = fbo(W, H, 0x8058, False)
        s.quad = Mesh(
            s,
            np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0.0]]),
            np.zeros((4, 3)),
            np.zeros((4, 3)),
            np.zeros((4, 3)),
            [[0, 1, 2], [0, 2, 3]],
        )

    def frame(
        s,
        cam,
        eye,
        meshes,
        lights,
        center,
        radius,
        casters=None,
        catcher=None,
        occluders=(),
        amb=(0, 0, 0),
        exposure=1.0,
        emit=None,
        mode=0,
        seed=0,
    ):
        """lights: [(direction to the light, rgb)]. mode 0 = shaded meshes, 1 = floor shadow alpha."""
        f = s.f
        s.acc.bind()
        f.glViewport(0, 0, s.W, s.H)
        f.glClearColor(0, 0, 0, 0)
        f.glClear(0x4100)
        n = len(lights)
        casters = meshes if casters is None else casters
        for i, (L, K) in enumerate(lights):
            L = np.asarray(L, float) / np.linalg.norm(L)
            up = (0, 1, 0) if abs(L[1]) < 0.95 else (1, 0, 0)
            LM = ortho(radius, 0.1, radius * 4) @ look(np.asarray(center) + L * radius * 2, center, up)
            a = (i + 0.5) / n
            jx, jy = (i * 0.7548776662 + 0.5) % 1 - 0.5, (i * 0.5698402910 + 0.5) % 1 - 0.5
            s.sh.bind()
            f.glViewport(0, 0, s.SM, s.SM)
            f.glDisable(0x0BE2)
            f.glEnable(0x0B71)
            f.glDepthFunc(0x0201)
            f.glDepthMask(True)
            f.glClearColor(1, 1, 1, 1)
            f.glClear(0x4100)
            s.d.bind()
            s.d.setUniformValue("M", q4(LM))
            for m in casters:
                m.draw()
            s.acc.bind()
            f.glViewport(0, 0, s.W, s.H)
            f.glClear(0x100)
            JT = np.eye(4)
            JT[0, 3] = 2 * jx * 1.3 / s.W
            JT[1, 3] = 2 * jy * 1.3 / s.H
            M = q4(JT @ cam)
            s.m.bind()
            s.m.setUniformValue("M", M)
            s.m.setUniformValue("LM", q4(LM))
            s.m.setUniformValue("L", QVector3D(*L))
            s.m.setUniformValue("K", QVector3D(*[float(k) for k in K]))
            s.m.setUniformValue("E", QVector3D(*[float(k) for k in eye]))
            s.m.setUniformValue1i("sh", 0) if hasattr(s.m, "setUniformValue1i") else s.m.setUniformValue("sh", 0)
            for k, v in (("bias", 0.0035 / radius * 1.2), ("mode", float(mode)), ("cov", 1.0 / n)):
                s.m.setUniformValue1f(k, v) if hasattr(s.m, "setUniformValue1f") else s.m.setUniformValue(k, float(v))
            s.m.setUniformValue("amb", QVector3D(*amb))
            f.glActiveTexture(0x84C0)
            f.glBindTexture(0x0DE1, s.sh.texture())
            f.glEnable(0x0BE2)
            f.glBlendFunc(1, 1)
            f.glColorMask(False, False, False, False)
            [m.draw() for m in meshes]
            f.glColorMask(True, True, True, True)
            f.glDepthFunc(0x0202)
            f.glDepthMask(False)
            [m.draw() for m in meshes]
            f.glDepthMask(True)
            f.glDepthFunc(0x0201)
        f.glDisable(0x0BE2)
        f.glDisable(0x0B71)
        s.out.bind()
        f.glViewport(0, 0, s.W, s.H)
        f.glClearColor(0, 0, 0, 0)
        f.glClear(0x4000)
        s.r.bind()
        s.r.setUniformValue1i("t", 0) if hasattr(s.r, "setUniformValue1i") else s.r.setUniformValue("t", 0)
        for k, v in (("ex", exposure), ("mode", float(mode))):
            s.r.setUniformValue1f(k, v) if hasattr(s.r, "setUniformValue1f") else s.r.setUniformValue(k, float(v))
        f.glActiveTexture(0x84C0)
        f.glBindTexture(0x0DE1, s.acc.texture())
        s.quad.draw()
        im = s.out.toImage().convertToFormat(QImage.Format.Format_RGBA8888_Premultiplied)
        a = (
            np.frombuffer(im.constBits(), np.uint8)
            .reshape(im.height(), im.bytesPerLine() // 4, 4)[:, : im.width()]
            .copy()
        )
        assert f.glGetError() == 0
        return a


def fib(n, lo=0.0, rng=0.0):
    i = np.arange(n) + 0.5
    y = lo + (1 - lo) * (1 - i / n)
    r = np.sqrt(1 - y * y)
    t = i * 2.399963 + rng
    return np.stack([r * np.cos(t), y, r * np.sin(t)], 1)


def cone_dirs(d, ang, n):
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = np.cross(d, (0, 1, 0) if abs(d[1]) < 0.9 else (1, 0, 0))
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    i = np.arange(n) + 0.5
    r = np.tan(np.radians(ang)) * np.sqrt(i / n)
    t = i * 2.399963
    q = d + a * (r * np.cos(t))[:, None] + b * (r * np.sin(t))[:, None]
    return q / np.linalg.norm(q, axis=1, keepdims=True)
