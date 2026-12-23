from canvasx import *
from overview import overview
from heads import heads
from detection import detection
from fusion import fusion
from training import training
p=Doc()
overview(p)
heads(p)
detection(p)
fusion(p)
training(p)
p.save()
