"""Render a 1200 x 720 instrument panel with an articulated enamel duck."""
import math

import cv2
import numpy as np

AA = cv2.LINE_AA
INK = (43, 36, 29)
WHITE = (241, 245, 236)
MINT = (184, 232, 115)
MUTED = (169, 166, 150)
GOLD = (83, 193, 254)
LABEL = dict(beckon="Beckon", wave="Wave", palm_stop="Open palm", thumb_up="Thumbs up", none="Neutral")
ACTION = dict(idle="Standing by", approach="Approaching", greet="Waving hello", praise="Happy sway", stop="Stopped")


def text(img, value, xy, size=.56, color=WHITE, weight=1):
    cv2.putText(img, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, AA)


def stage():
    img = np.full((720, 1200, 3), (29, 25, 20), np.uint8)
    yy, xx = np.mgrid[0:416, 0:564]
    light = np.clip(1-((xx-280)/365)**2-((yy-220)/300)**2, 0, 1)
    img[120:536, 612:1176] = np.array([39,38,29])+light[:,:,None]*[26,33,24]
    for radius in (58, 115, 176, 235):
        cv2.ellipse(img, (894,450), (radius, radius//4), 0, 0, 360, (69, 77, 54), 1, AA)
    for y in (76, 555, 615):
        cv2.line(img, (24,y), (1176,y), (72,67,55), 1)
    return img


def duck(img, pose):
    scale = .88 + .30*pose["depth"]
    cx, cy = 894+pose["sway"], 348+pose["bob"]+18*pose["depth"]

    def point(x, y):
        return round(cx+x*scale), round(cy+y*scale)

    def oval(x, y, rx, ry, color, angle=0):
        cv2.ellipse(img, point(x,y), (round(rx*scale),round(ry*scale)), angle, 0,360,color,-1,AA)

    oval(0,112,100,14,(40,45,32))
    for x in (-39,39):
        oval(x,85,12,22,INK)
        oval(x-4,101,27,10,(46,133,209))
        oval(x-7,98,22,6,(85,190,251))
    oval(0,32,86,65,(49,108,151))
    oval(-2,27,83,62,GOLD)
    oval(-18,37,49,40,(145,222,255))
    # Pivot the wing about the shoulder for a visible greeting stroke.
    angle = math.radians(pose["wing"])
    wx, wy = 65+30*math.sin(angle), 22+30*math.cos(angle)
    oval(wx,wy,21,38,(49,142,203),-pose["wing"])
    oval(wx-2,wy-3,17,32,GOLD,-pose["wing"])
    oval(65,22,13,13,INK)
    oval(65,22,8,8,(176,196,184))
    oval(65,22,3,3,MINT)
    oval(-9,-41,83,70,(51,139,196))
    oval(-11,-46,81,69,(108,207,255))
    oval(-21,-67,62,40,(147,222,255))
    oval(-20,-119,13,22,GOLD,-28)
    oval(-3,-119,10,16,(158,229,255),22)
    oval(-20,-49,62,33,(69,103,114))
    oval(-20,-52,60,31,INK)
    for x in (-45,3):
        oval(x,-52,8,13,MINT)
        oval(x-2,-57,3,4,WHITE)
    oval(-22,-20,28,12,(45,124,200))
    oval(-23,-24,29,11,(71,171,255))
    oval(-29,-28,11,2,(166,225,255))
    oval(-35,34,10,10,INK)
    oval(-35,34,6,6,MINT)
    if pose["hearts"] > .02:
        for i, offset in enumerate((-88,82,108)):
            phase = (pose["age"]*.8+i/3)%1
            size = (8+8*(1-phase))*pose["hearts"]
            t = np.linspace(0,2*math.pi,64)
            heart = np.column_stack([16*np.sin(t)**3,
                                     -(13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))])
            shape = heart*size/16 + point(offset,-72-phase*98)
            cv2.fillPoly(img,[shape.astype(np.int32)],(160,143,255),AA)


def render(base, obs, pose, log, model_name, simulated):
    img = base.copy()
    text(img,"DuckGesture", (24,49),1.12,WHITE,2)
    text(img,"ROBOT INTERACTION LAB", (271,46),.48,MUTED)
    text(img,"SIMULATION" if simulated else model_name, (966,46),.61,MINT)
    text(img,"Gesture vision", (24,108),.65)
    text(img,"Virtual companion", (612,108),.65)
    img[120:536,24:588] = INK
    if obs.frame is not None:
        h,w = obs.frame.shape[:2]
        ratio = min(564/w,416/h)
        resized = cv2.resize(obs.frame,(max(1,round(w*ratio)),max(1,round(h*ratio))))
        h,w = resized.shape[:2]
        y,x = 120+(416-h)//2,24+(564-w)//2
        img[y:y+h,x:x+w] = resized
    else:
        text(img,obs.status,(175,335),.7,MUTED)
    duck(img,pose)
    for x, title, value in [(24,"GESTURE",LABEL[obs.label]),(245,"CONFIDENCE",f"{obs.confidence:.0%}"),
                             (435,"VISION FPS",f"{obs.fps:.1f}"),(612,"INTERACTION",ACTION[pose["action"]]),
                             (966,"TRACKING",obs.status)]:
        text(img,title,(x,577),.36,MUTED)
        text(img,value,(x,604),.63,MINT)
    text(img,"Event log",(24,646),.62)
    for i,line in enumerate(log):
        text(img,line,(170,642+i*23),.45)
    text(img,"ESC   Exit",(1063,697),.42,MUTED)
    return img
