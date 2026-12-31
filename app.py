"""
CSX Portfolio Optimization — All-in-One Standalone Streamlit Application
========================================================================
Single-file, zero-external-data-dependency dashboard for Markowitz
Mean-Variance Portfolio Optimization on 9 Cambodia Securities Exchange (CSX)
equities (ABC, CGSM, GTI, MJQE, PAS, PEPC, PPAP, PPSP, PWSA).

Run locally:
    streamlit run app.py

Deploy anywhere (Streamlit Community Cloud, Hugging Face Spaces, Render, etc.):
    Upload just `app.py` and `requirements.txt`.
"""

import base64
import gzip
import io
from typing import Optional
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# ============================================================================
# EMBEDDED HISTORICAL CSX PRICE DATA (608 trading days, 2023-06-28 to 2025-12-17)
# Gzip-compressed CSV encoded in Base64 — exact match to the 9 CSX Excel files.
# ============================================================================
DEFAULT_TICKERS = ["ABC", "CGSM", "GTI", "MJQE", "PAS", "PEPC", "PPAP", "PPSP", "PWSA"]
DEFAULT_SPLIT_DATE = "2025-04-30"

EMBEDDED_PRICES_GZ_B64 = """
H4sIAMHgNWsC/5V9y65tu21lP9+yb0GiKIpqOi4jqAIC3MAB0k4jf5D/R9bUc5DSXNvpGL44e5AUX6Ikcq7/+5///V8/f/nnv/78
9V/+/q8///Lv/+/nX///v/3t58+//P3nz7/9+defP//8y5+f//n753/+4+9/+ScKlP4I8gfpTwxRww+lEP5P+Enh+f/U/n8kpc9/
VG7/wUn6v/wU1rAJ1EUgNQLx8xcUUydQAxJ4qMXqCKQwCfCQoCKBh2kNnkAOk0D5I6SHwPN3HLsE/PxZHASe/6jUCdBFgg8BXgTG
EtqfBZRgEgiLgACBvAjUTiA+f9YxKRAuoRFQT0AmgTIkSF4CVZSgeAJlEPjQvyzh0a4GJOAliM0KH1AaftCXEMcSGAi09Tw6LsxA
IE4CAn6QQAePa3UC7V/yQwDMGGkSoLI9MfEg0BwJdUBeB7H5QQAdhE2g66CWTqCpmrInwFOCEIFAQgLsCaAnxjIIUO1+EMrzZxWU
OCUgvhLQRQBigeRCIA7tOAJ1EigM4cwYC3lYQbpsNhYoLAloeyJlDOcIBD46cgSiJzCMBUrUrwTyJNBdfhAwEghYIQVnRpIlAZiR
uhkToQ66gYOXoFwliOiJCWKhEUAr0DKjdlduxiLCJWR0ZZ/S0lKiClhhpDRFT+wEbDjrHyH6JaStg0GA0JWLkeBDgBaBix8oZuXu
ymKUqCMrP8Ip5IPpiW1j0Qqu3MMZCfBXAooEZEpglvCYsfnYWEKPhQhWUBON7AnoIoBbW8UlDE8Mi4BZQr1JEHUQCAeB6Ai0rNwJ
dFcOArtzaRJk8MRnf7MEHj9otEvdBOYSSoCNpRPIngBPAsOV++48CIiAEpOeWflDIC8C6Y1A8mY0BGQtQc8KRXgpZ6a0YwnF64D/
lwTUE8hgxtw8kb8pseXEljcMgaGDjDoI4dyZPgTI68BIEFbhMFLaSSAtAgUIFCAgGSVIZnv/EFh+UDK4sgwCzz+IHktAHTQ/oF3i
tL0xMkpgCPhgakm1EZCLBNwI4L7Ql4A6qItAAgJDB8zrHyYBcgRapdoJMATTJND+IaIVDgLRE8h+CXlu77TywbJC7Wm9EyBQYgYC
LJhUDwK8CAQgkE4Cqe5yPwCBZcYcgcAIprQPEjOYGgECAjIJMGakkZVbeZwTEjiWUBYBVOIg0Cp8VjBjq9YTLmE50jxwZC/BIkCr
VgYCcVmB9VxC25C5ohmDW0IrdY0OMsRCI5AGge6j1SmxlbrdCnhmGgSeqnBLoOeJpY60jgTQDxI6UthHHtRB/pVANueFYwnqCUQg
QLiEcLdC9Z5I+9DVCUwJIt8ciYKXwDiSIXBdAjk/6NXtIqBIIEw/SAoEyErwFPdOAj79AHTQk2p4I7A97BPOawkJdSCTQDf3U5f+
UKgoQTgIoATFEyhIoLlyQUdST0AXgdwJVCRA61T+kUDn0dcQqIsAAwHFJSSvxEUghl7qdgJwYjE6SLg7dwkICKRFIJ5bGxLoSbXr
gIEAOwnaRmvzQfIZySwh/9SmnXGB0eUcoRDHMct5MgngZeIJ0gkBf6reiKSArx88r7TVY3lqsO9E6hWA+M+f1+ZfHf9UQ9uEMWw8
WIBg/Z+M3Pl3A3QvnpuS0R/gYf2fhDzWP3yQMBcRGFBXNiQwYJTJP3W8gP5aOp4XIVVv9vuUqBbPiAf7IX/Un1q8ov36pjzx1CsO
t/7HfgH0F3wim/gqS3/An8LEU+ef0X/wHmfHMPL/lKe1nWYMPsBmMvEgP0TgpzqtBfmbooSWYT94mZdX6D+fPFpbCZp6IlcG/+27
YUD8k8gjrv9jf6ZV+zznCYe3CaDhUf6P/WXfl/X13/A8I9vK/wmXKgR4zGDJJKDh2VZ/n8K0ijq8qYhSOPDL/+NTl1p8Qf/bjvXB
84p/Avwn/tpR8B0//WfHL/JPE3/zf7yIVD3jN7b8Z/C4jTb/mf5fLvETn5rU4hX9j+ESsFzyT3xK0oFnkD/eNpBw+n9s+bPj8xm/
STD/0BWfHD4e+ID8s4n/+JSTI37ylt/635l/EP/EH64f9ZcRD/ZH/Md+7Rye5NSfQBEy4tfbL674Q3wA/Ny/AB82/sl/Bq+4ftRf
i9KuP8THC37yZ9n3XmP96vHk8PkNL3d8mvhy5p+GH+eRsf8Uj+eJH/mTPH7WcEXn+iPY71PDWbwgvlXiivji8Gnpv9cPNSGeIP/o
Zf3U81eA/ROL2H4uP/EKeB7+1//M6S+s8/qUv3p8Hniul/wv+2Jh4A/+MuKHy8v+ketX/mXyl63/5T9hXRe88tepv3LZv0/72fqH
Wv0mAdYfPf+cv/GP0/9zOPEJ7VfWpYTBp7F/Tjwjf9p3Et3+/SCH8s/642p/Rbxe8XnUP7mc9UvHY/3c7saM/DrwgvJHuFub9q/r
TsXg68TTrr8X/3YzVjD/VHMCopb/Cq97LWc/3beLmL+A/5P/ms9NPB7lO17e90+Cg7QUWADBBauYAqQ4A9B6wZUMGiS44s18nCBw
BeuWWtLFBLJDCA+RKMG6pc71IoFADqnXGCC9SmAI1K8E1muFIZBAB4VfToH8SaHjIC0vErT4LPErgXWtJfFiRl0OcqkDOwG2V7yD
QIRCooSXRN4JZHs/OjwxoB/ISyXTCazrjLkEQ0AgFF4I1N8JKLpydgT6mxESiL4YmsEEhzEkEK8SRPQDcxr0S4jrQsWkgykBoSeG
qwTrWmuaMXgraDjqMSQgfgnBJ/QyC0K+OVJc11ozI2NGaxnVSnAQWH6Q5Y1A+ipB9RKQr4m/64CWFbJeJCAkoFcCyUsQPIFqgukg
sC+Z9UIAHmDRlQkIZE/gVGJGAuIJyO8EwpETBQjsS+Y3HawliNuZGoGnMm2kR1YveDISeAEeAngdpuisaAhgKJwb04cAjScjb8VF
AB3xJgHB9aghoBDNcwmqZ0KikVNfJVBoJQjhKoH8SkDzQUCAwHO9JjsWrQ7DgT90qNOIA4/HOwzF/tLgvIggp5tsEtGLGB4K3LZE
kFGv2USQAN0keArcroHyhj81wIDniedLGBwP2N0CiM8OH/0BW8lnglEddbzc+OOWtMLI13cdX8cF89WChPLTzQWfAlf1zYMYE9E1
BlqBC/wVL+g7no8LHsR/DjgaPD7e8HTl/1yweg+2+PAtCTwXnB2fL/bfrREzDbLHl4v8Vn+M+Oz891PcGv2V+lYQ3EqSVtue+g/Y
gFHqywXXB5/aBYEe/mP6L84LZsTz1N9bBpslVeF1wYv4PA5YQ/+lHPwJ8cnjZR4w5YJnqEqBPwO+THx98f9iLgii4/8c8Mu+Rxh4
lH8W9sLzgnzbP/UDvng8xq8kOCCG6uRfB/xX/pkQDxdMHc/zgkAv9ieoqeXOP88LivqCnwf8zAuP638uWPhb/prn26xX/c0LtokX
j58XJO20H9Th2wWnerziBcXE08IHwEeHP+Jn2i+H2/p9/jPrZzyWcVj8Qf+0Llj49B8WeCfnq/1oPhCM+DXxw/jOTjL9x8hfnP1K
/6uj5aT3p4bi+c8Hglv8pgAPXIBH/nXiR/4g5K9wwUt04rlfkKL+DF7Wy1tMUU79c3/g2WH2ZLvPXwk+sAz7Rb3ik8VLPvgP/6Nw
xbsL2iwen/JX/vlHyzZT61re8vPG96eX5xKkRNSf/qhuN+tLXvwR33cGexLip4JUhQvOC16QPzv5P+IO+Qf/DPKT/Mr/k7+1kMcX
xI9ipu0fIZv45yd/W/6ofyLAi575g5/zuLb4mfrH/EX75nri2eRvfvKnZujUSXhB24r2hMm4539c/0f/EGbPc5yLv6n/fLX/J38p
QY9KCh6f44EH+33qt4En8D98YGOGYD7k/xzFlaDBgY4HHsZi/MTnn1LhgYGO/DvxdeNRfmm9V+uBJWL+xwcqtB/yrz+lPxCWi/y8
hyTGzuTxTz2ED0wNT3gfZAaOmv+G5X/5yV+lP7APvEA7PYfdhNlbb5r9DD5Z/olgIIBpN/OO/Nn4K+CltZ6tB66EDcQc9mJG/jrw
ZeLB/2fjaYKe8JE/2wMdyq9D/6NBJGH7cAr7P4C/wX/sJ9tNustGtP9af8Mnh3/qyUKAx3kIPvknY//81H+lQINQj9+C/Ae+Z9Zk
/Dc/9VvR3Qcy/B9bhyeeNn/Q/+f8OvCdPxXIvx0/9N8zWzL7b37yXym7watNjDxahvjJUL+Qxz/1fEH7jV1ix+9a/+qdTqD/T/1W
WmU68g8p8g9gP14PbLj+T/4qWQF/yL/wq3OaEM8j/m74jPM9vOYgEuI/+hP2+Zfh/DIbNHq3RvL4j/+3+umGZ4IGIV6zaQn1Xye+
2y8V5B+gwSGNUcrVIdjwLX8R4PXAo/057Ae6jo9Wf33/w/XPBhFew3mbv7T8lcXln6V/hgYH4jkRZfDs8HzYb+r/oj956q+S6QXP
gvNdy/8Nf2mjPQtPxdtv8t+jQAHxxfLv+IwNkhj/HU8bH8PgP/MH+m+HJMhfJz4O/ib/ZMy/Q/41eSBVAU8W3+sHhvprdJumNfog
FfT/5M8cXvJHxPwV6YrnyR/z39g/cYziDV9u6+/42K+s5vmDZ/7Z+6889ZtdP4H8ptu2rAZZxD/5JDPgBfEKeJ3vCEb/LX/i/ofx
m+jAV7f+J/81zNQ/4gkHYfr9FXv+2eZvOe2vyF88Xub+T9Cgw9DgO4dQypiVdPKXuX5okDP4NdzIS38Qfy3/Qv2tGL/TZTt/XfyX
/OU5vw7+fMGzn8508VNa/Zd3H+mo8jLKH+D+ouWfnT9Kz5/Yox4x/mGoj3kNwQXkz9N+iO/yx95T0onlugZKt/+Wnj8Z9Gf8d28M
Udou2eZJDX91eJP/AF92/jfrrxM/5llx/4DR+1j6cN6T/4NsfAzGfxPh/hWhwVd0zcMi/zjrl9GgnlD/Ee5PpMX/iafJv3f4k/Ff
aBCWPZtu8Nnk/8E/XfB7GHbn/9Lqx0yw/urz18SHcMWv/NkHBEz+izBwlPNdfzrxfebK7P8B7o9y0St+2X/wrz5+hv/ksqaJEU/0
K74rM/duTXHrb/Un4svhf10Zmdf0IvofsdMf7r/N/8b9cear/Xf+7Xg2/GHUKCe5yu/snyucHyKB/HuIFuOf6g2P9puDRnXaz+S/
tOqXjtdw+P/At12i2x/4P/Xnic+w//OYEpJL/tKev7/jx/tn4Sue7PqLHusf/DXMjxIYfHZ4OfCjs6kl4yc8QH/a608YOSzV1w/T
fi2Y23cdDP9i11/kBc914i1/bfN/G4/2CwHWX0cbNe7fbZK98GaTxPgPjgvW0W1v+T/5k+ETLRnyR6xo/zLtb/Fp3h91+cXkHwL+
d/956k+4f3L+D/sHz8OY47/yd8cLH/hhf+ar/PKOjzB59eF/iT9t+RPtJxn3fxiQ4OZlT/yL0saP7wJs/oR4Bv4pXPHR4SPW37B/
jYnXhmfAk8OHw3+wtfDEJ6e/cOhvnH9lNsiKgv5I7P4r8fC/jPcf2fMvU/4I+KG/Cvk3sS7+4H9P/crq8+8Vv+pnw79avIQD7+9/
jP1S+IbH9yPZ+BX/teVPXL+RXxnll1P+CvXvmb+j7s7rqf9o5K+9/gX79wGDDPyzqb/Z47Pjn1B+fP/LfNqv7vuDyf/AT/6yzg9F
AV8d/+jj94IH/UdnP9x/R/xX7z8F9B+jlb8Y+8HMfH//bfYXkL/Vv7j+eNi/wvtzk9/g081+Rv844NPxuH55rz/6+WfsHyP+m/7A
/rF8s3+A90tZ8hewf6t/3/AV8WX5j1m/tz8f8ZtgwKzhkT95+5/8BQaMOn/Q35M/Ad8noa3+02E/5J9N/u5dUlb/I3/kpf8M/tfe
fxDPh//IV3z5gi/8K/8UHF7e5KcVP3muv09oD3w+8QXxO35YAP9N/mTwtPDIX039NfQ/8h+j/nb+ZwZ8dXhFPJyfxv2rx+/8k3/D
L/2j/DFa/hHrH4b6HfDr/v3Bs6n/epVh+Qe8v3/sl5C/zPuzwR/q9wj/MN5/HicQQv6l3aev9Rs84/6dVv4y/LW9pyw8Yf4yA64b
T+A/T/0Fz7xMuH+ywesVT5P/0B/G/4v8BPI/+QPE7B9StPyN/zz6i6C/dn+5/4zTuX5C/GO/1X/QB7QLQf7qeEJ8wvv35OXX1s+w
+OP9TQTC8H5g8Kn3I+z1n/4T8f6e3Pqf82+E+DH3131Avnj/3/g2YF3iTvMX/0lm/44ez+08tPRHmL8T3N+N/BnN+ttcjMAHJji9
4rf/GP7S7jP+Afvzxf/agHWJiMf8S9h/RGv/S4jXKX+3H4dX+y/8jp82E2PWb+qPfuVZ/P5h8DT13/lX8vKf9kf5n/op7G2OK/rf
Bd/yN+j/yT+GP+bfxKh/neefhPJXs/4cwxs+r/Mbyj/uAyb/nDB/mP6xjSeQn2K7j1j8jf8xDngDfwI8Wf505r+I9Xfx+Dz5D7x4
/oz9k+38buSXD36HSb+ls/5vzi8Hvkw88s/ovxHPX9XrXx2eD/1P/vP+2+LrxA/702H/COenZOO3DZEYvOVv1j8+o4D5n57zo5Xf
5A/0H178V/9VH9AWBft3/003/1/6N/g88Qnsl277l5z7XxthMfJHPfSXMP6i5//oP7zhya/f5X/6o91nbTGz2b8veC9/y3/hm/zJ
1J/ByR/J4TF/EH7gheeAseXv7G/xyD/d8T7+6Ng/K8RPe380+PLF/wnPn2m9nxq8zvVf8ifh/c3Go//HFX/xghd/f/TMv5j4a/kX
8EGO+DvwaD9KVn+BX/2Xl/wMeLbrD2f+L8hfvfy2/rjh5cCD/p7zJ1yTO/kxf8jGo/zlp8CnxKz+TP9PXu//BPpz929W/oznb53z
T3D+of5+gvyhfzJm84GOOf809+88RrMLpDmLL5j/1iinjP6ZPCaze/+gwRc8/5IbRrV4aR+uc/4z+eP+sz4wMvefPMaq8fxi8Qr9
t2/42vrhHH7Kj/1TcsXH3s/r8J1lFP4dn2b9euEPX06a8y9Qf3Y8m/rX4QnxOuZ/Zv2Sx0Q1nl8cHu9vZc4vWbw4/0f9C0P+zuGK
L/P8lmD/nniBDxyVsOQH/6Ewz9+jfpSDv/nAlefvzs85Gf4K9qvX9e/zM9afBq84P5ac/dv5mXz9i/GXzAfu2OPZnL9v+Pp1/WX6
/0V/Lf6s/OLxOu13w5/rzx5fHf6MX3bzc2b9Y55tbpOWv2L83eV/8qfRH/KvmD/WIDnwb/Wn1R/6j+L5a82vzvq943neP9BFfrx/
Ulp4BryLX6s/Pj6Qlk3+aPVngTaHzIf+2HxgjD2+zPuL7v8ZPpBn3w/Drl8AH8Ncf+ef6Vj//IUNvenvuT/E9Wc9+ONHg0/+NPGN
Te+SsXjzqdcDnyY+AV5veL7i2eKj4Y/vz7MZ0q2/mPurjh/zu+P9DL9AfupPHX9GvPnc714/4quxv0Ty/Bdeb/JT+LL+Avd34wdS
vP4oOv2j/QXuv/vNENafHc8zfgFv16/wFfsj/tv946H/gPZX6P841y9m/5Fg9Md7/of1vv4y66dX/PC/9YFCK786/uzxU//l4j+p
5z8FvBx4Qv1lw7/NP+P+5/DYf8ThlL/NPxv5rf/D/Nf+fRyLl8kf7U+Q/4Xxe9m2fm7zz0b+CPP73X+EEK8OH4NbPx346PPnrn/a
/PQX/zH4dX7d+1+bn8b6xeq/wgfCRvwXzz/d7If6y/7jVBbPjj/j+gU/+s7z/G7w5Yv+On9G/R381ez/N7y4r9Zb+1XHH+1fCT7c
P3+dwuJ3/XpZf92fd5n46PHR4HPVg7/iB0TqPj92PJv6e8gf3/CNP0P8PPnvtF8AvJj+H/L8xeKjeP7C7ocPLL5Y+yXMX5WveCO/
Wv6sr/z3+iF+2vvNTpOSj/1XyNt/82/z0wXarAf/APWzHPXTtn+bnx7vP3Thb3484+L/bX56vB9c+Ct8/wHrHwW8fT8SNvtfOL5u
Z/M/t/wZ9jFFGO0Hg/F4/jH8dcofuv0P+bMe+Qv5r/eLLj+Z/V8wfi/1c5ufNvr7gudz/2/z0yXsNhfpVUoCvPn5lUN/sVj+ORz7
Vzrqf+Sv1v8MXvVYf3Lrf/JP4Jf4UcGfTtl44P+cn8N+JnD+y5g/hmfZ9T/n57DvX3os2vyJv7gRyfn/k//Cvmay+G4/85Mf9v6k
zz9HAnzYIzsj/4QDj/x1xm/HBwX7Vz6+4nXwrxPf9VcZ8WF/f4Xnyix+zMNu/cHIWO9/tPknGnyff4afWCz42ztd/ow/qRajsV9u
9RvIP/RfoH+zmN83DJ6/zPtjtJ+C/Gv9evpPm38WaDMrM8vB/oe/HRTJ+H/u78fBrz/D+gsd+kf+9v6+62L1byn4L131t99PwP8N
fv6EFYUb//Z+gvILzt8F/IIZXfH2/aSfRQLWH8XUj95/YrX8FfEKX0dN9eK/+Y8xDzjx2u/PsX4u5v7rwEcjv3b94/45v99UL/Gf
+/sx4Lv+CPbvgv2b7v4r9/eTAPIz6i/sT6smvtxf5f5+DHgKvv9azPtJdvZr78cH3tgP+4dO+XW+f0bQH2H8mu83Jc+/GnxpkCt/
Djf7pWDe36z9O//0jpf+/rzrxz4Lb+ZH5/ez+GJ/6e/Pu3+rfwtj8O/xM7/f9cKfrf9Xxfkvgo+6vuCzjb8aPL7QV7w4/uB/fX7v
F/7V5h+0X59/Xv43Pv1u8e792fiPxSe98d/vz+mIvz5/NOufxDf77fw58Mi/JfP5RVrgz4BP1v+w/6zPn1n7J3N+kJ4/Yf0lHPqv
Xv+M/IvNP4L5uz3MlOj9lxXwtn+jf0sn4A/EFPP+Sbv/NY/5515zDP4Z+SeT//SK/6a/BD8/OH4gITr53fuxtV8i8B/hKz4b/oWM
/uH8hfzBfi3/7vX3b5lYfEL9xd3/m8f8M/YvdVmW/vD7cev7bQbv8l+vnwP+QIdg/7Zbf5t/HvL387MYPPqf0OSfEW/3v+fffmKt
cH6Y+SNv+yM+GftJ9x+8vxPsP2zyG7y1v/T+J3P/oAdeAO/6N9Tg5Y5nwKuJ33H/HGD+S7D/rOsP+ddZf9K6P5v66/uHmP6P4Pjv
/An3j4s/fj8xyRVv82fDO/4J+UP/bR4/jW3wp/zz+3tp18+Iz7/xz9i/GKH/NI/5Z+y/uq1foX+7rd/gi9WftZ/R/6o/Dd72zzW8
0x9/wz/1JzzzOfnxBw5Af4gnp3/kH/HHAXK44pOTH/lHXP8L3vbPGf6jfsL+v8N+lJ39Gl7P82fShY8QP7v+TOv+aesff2Aiz++H
Wnz9Fa/Q/xiTk3/Mw228eHzB/slDf8n2z7X8u+0Xrvi48p/2/A32L6C/Yb+C+6/1f+39j5D/LR71Lyt/Gf7Z4QXw4cy/Vv9t/vk3
vMD6Q/X8yw1v4g/xJ3+d9nvlH7/xf/In8q/Gf+D+G/ij/p/6E/gXmz/g/mh/P9bi0+Tfzx/9/BgAb/wnqJff2v+Cn/v/+v4h5O82
/yzwTNhrmYUXeP9Z3w+0eLXxU03+MvqXK746+U/9F6g/Op43nsKJd+s38mePjz8CY9bj/iRc7Jc3HuR/8rfB64Ev+P3hA597zE77
R5N/8VdFZH5/EO6v2vzzwEvHC+Lx+7/lvv7SY2bh2ef/+f1i0SteHZ6O+I3Qf3auv77LP/AB6n/Hv/1w9js+nvF34Mnpn479E/s/
T3ya+HSuPwbU350/TzwBXi/1U77or80/C7R5uvyDP3DV8WLyT/vN7GG/tPzfyc/v8d/mny3+rP+w/jjwY555xw/5/c/q78DHyR/z
h9k/6Svex+9hP+Ej/kB/MVv7n/r7BS8Oj/t3kN/xZcp/4f+P4PWL/P8Ivjr+Jv+rP/+G4vA7//GRf8b90Wl/xIvDh6P+YR8/u36o
kH8Y4q+A/PMH1vb6I8RvCi7+T/74/faOn/yf+d3o4j/49V/4I56m/9NZv0Q68t+BT5Z/wPop6hH/2ePF4Rnx8P7yxr/Y/BGP+M35
4M+A12/6f8Ejf19/6Bt+50/kH4M5P7n4VcTT4q+ATzZ/RaM/PvKnlz/yzX+veLrpz+cfu/+oPz+e/Mu3+GPwnzt+fA9j17+K8Wfw
8/u9Rn6KFt/5F/Q/Rf7s8TT3H/Qfudl/80f5vf0Mf/x+COviD/Z/zt9m/+Ij/sJX+YvDy+G/Bn/Ir9/0/4IH/jv/8QWP9We+xm+K
tn608jPi6fSfNr8y9p982f/1d3yx+Iv/0Hv+iHB/J2f8U7ifnwLg1/y4wPkJ8Zf6nwC/+ofKWT+R+f2XOz7N/p9y4a+/81/9Q/KC
z9/xZeIV/L8gvuL5Q7z+1vxzPeOH8P1ZwxVfBz6HE58QX+QmPw2df8EXxFePn/03Oa73g40nj+/3D4hnJ7/BM9RPha/88xf9JT7k
V4+X2/oryF/wB16D4vmnzz9/wTO83xdeeIg/mv1jV7zs92MOi/96v+4/EN3jJ9N5f8LHT6Oe+Dl/MPF4fuy/Pxahf+bEp9F/DvIv
fDvyFuxf6vZTwM/+z4kPBx77H+37bZ9/Ht+f01P+Stj/svEC+DU/pMf5oX9MV6rHr/fPPv88+vf1XH+/f579Myt+GOSPYfZ/1vP8
YvuP+IqPU390nP9SO/+ofMXP/utM5/1PxV8wjLrwYP84+89yPO+fisEv/0f9t/k9F78Lr/D7e6P/iT3/Ob9349/6X9X0j/Hg/z+m
gnbelpgAAA==
"""

# ============================================================================
# PAGE CONFIGURATION & STYLING
# ============================================================================
st.set_page_config(
    page_title="CSX Portfolio Optimization",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1e293b;
    }

    .stApp {
        background-color: #f8fafc;
    }

    h1, h2, h3 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        letter-spacing: -0.02em;
        color: #0f172a;
    }

    .main-title {
        font-size: 2.15rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
        color: #0f172a;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.75rem;
    }

    .section-header {
        font-size: 1.35rem;
        font-weight: 600;
        color: #1e293b;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }

    .card-metric {
        background-color: #ffffff;
        padding: 1.25rem 1.4rem;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
    }

    .metric-label {
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .metric-value {
        color: #0f172a;
        font-size: 1.65rem;
        font-weight: 700;
        margin-top: 0.35rem;
    }

    .metric-sub {
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }

    .insight-box {
        background-color: #f1f5f9;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border-left: 4px solid #2563eb;
        color: #334155;
        font-size: 0.94rem;
        margin-top: 0.75rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# CHART STYLING HELPER
# ============================================================================
def style_chart(fig, title="", height=460, hovermode="x unified"):
    fig.update_layout(
        template="plotly_white",
        title={
            "text": title,
            "y": 0.96,
            "x": 0.0,
            "xanchor": "left",
            "yanchor": "top",
            "font": dict(family="Inter", size=17, color="#0f172a"),
        },
        font=dict(family="Inter", color="#475569"),
        hovermode=hovermode,
        height=height,
        margin=dict(t=75, l=45, r=35, b=45),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#f1f5f9", zeroline=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
    )
    return fig


# ============================================================================
# DATA LOADING & QUANTITATIVE UTILITIES
# ============================================================================
def decode_embedded_prices() -> pd.DataFrame:
    """Decode the embedded gzip+base64 CSX closing-price dataset."""
    compressed = base64.b64decode("".join(EMBEDDED_PRICES_GZ_B64.split()))
    csv_text = gzip.decompress(compressed).decode("utf-8")
    df = pd.read_csv(io.StringIO(csv_text), parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.ffill().dropna()


def treat_outliers(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """Clip daily returns outside (Mean +/- threshold * StdDev)."""
    df_cleaned = df.copy()
    for col in df_cleaned.columns:
        mu = df_cleaned[col].mean()
        sigma = df_cleaned[col].std()
        df_cleaned[col] = df_cleaned[col].clip(
            lower=mu - threshold * sigma,
            upper=mu + threshold * sigma,
        )
    return df_cleaned


def portfolio_variance(weights: np.ndarray, Sigma: np.ndarray) -> float:
    return float(weights @ Sigma @ weights)


def portfolio_return(weights: np.ndarray, mu: np.ndarray) -> float:
    return float(weights @ mu)


def compute_gmv_analytical(Sigma: np.ndarray, mu: np.ndarray):
    """Closed-form Lagrangian Global Minimum Variance Portfolio (short-selling allowed)."""
    n = len(mu)
    ones = np.ones(n)
    Sigma_inv = np.linalg.inv(Sigma)

    w_gmv = (Sigma_inv @ ones) / (ones.T @ Sigma_inv @ ones)
    gmv_return = float(w_gmv @ mu)
    gmv_volatility = float(np.sqrt(w_gmv @ Sigma @ w_gmv))
    return w_gmv, gmv_return, gmv_volatility


def analytical_efficient_portfolio(target_return, mu, Sigma_inv, ones, A, B, C, D):
    lambda1 = (C - B * target_return) / D
    lambda2 = (A * target_return - B) / D
    return lambda1 * (Sigma_inv @ ones) + lambda2 * (Sigma_inv @ mu)


def compute_gmv_numerical(Sigma: np.ndarray, mu: np.ndarray, long_only: bool = False):
    """Numerical (SLSQP) Global Minimum Variance Portfolio."""
    n = len(mu)
    w0 = np.ones(n) / n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = tuple((0.0, 1.0) for _ in range(n)) if long_only else None

    result = minimize(
        portfolio_variance,
        w0,
        args=(Sigma,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500, "disp": False},
    )

    w_gmv = result.x
    gmv_return = portfolio_return(w_gmv, mu)
    gmv_volatility = float(np.sqrt(max(portfolio_variance(w_gmv, Sigma), 0.0)))
    return w_gmv, gmv_return, gmv_volatility, bool(result.success)


def compute_max_sharpe_numerical(
    Sigma: np.ndarray, mu: np.ndarray, rf: float = 0.0, long_only: bool = True
):
    """Numerical (SLSQP) Maximum Sharpe Ratio (Tangency) Portfolio."""
    n = len(mu)
    w0 = np.ones(n) / n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = tuple((0.0, 1.0) for _ in range(n)) if long_only else tuple((-2.0, 2.0) for _ in range(n))

    def neg_sharpe(w):
        vol = np.sqrt(max(portfolio_variance(w, Sigma), 1e-16))
        return -(portfolio_return(w, mu) - rf) / vol

    result = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500, "disp": False},
    )

    w_opt = result.x
    ret = portfolio_return(w_opt, mu)
    vol = float(np.sqrt(max(portfolio_variance(w_opt, Sigma), 0.0)))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return w_opt, ret, vol, sharpe, bool(result.success)


def compute_efficient_frontier_analytical(
    mu: np.ndarray,
    Sigma: np.ndarray,
    Sigma_inv: np.ndarray,
    ones: np.ndarray,
    n_points: int = 100,
):
    """Analytical complete minimum-variance hyperbola via Lagrangian multipliers."""
    A = float(ones.T @ Sigma_inv @ ones)
    B = float(ones.T @ Sigma_inv @ mu)
    C = float(mu.T @ Sigma_inv @ mu)
    D = A * C - B**2

    min_return = float(mu.min())
    max_return = float(mu.max())
    target_returns = np.linspace(min_return, max_return, n_points)

    frontier_points = []
    for target_ret in target_returns:
        w = analytical_efficient_portfolio(target_ret, mu, Sigma_inv, ones, A, B, C, D)
        port_vol = float(np.sqrt(max(w @ Sigma @ w, 0.0)))
        frontier_points.append(
            {"return": float(target_ret), "volatility": port_vol, "weights": w}
        )

    return frontier_points, A, B, C, D


def compute_efficient_frontier_numerical(
    mu: np.ndarray, Sigma: np.ndarray, n_points: int = 100, long_only: bool = False
):
    """Numerical (SLSQP) efficient frontier."""
    n = len(mu)
    w0 = np.ones(n) / n

    if long_only:
        _, gmv_ret, _, _ = compute_gmv_numerical(Sigma, mu, long_only=True)
        min_return = gmv_ret
        max_return = float(mu.max())
    else:
        min_return = min(-0.15, float(mu.min()))
        max_return = max(0.40, float(mu.max()))

    target_returns = np.linspace(min_return, max_return, n_points)
    bounds = tuple((0.0, 1.0) for _ in range(n)) if long_only else None

    frontier_points = []
    for target_ret in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, tr=target_ret: portfolio_return(w, mu) - tr},
        ]
        result = minimize(
            portfolio_variance,
            w0,
            args=(Sigma,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "disp": False},
        )
        if result.success:
            w = result.x
            port_vol = float(np.sqrt(max(portfolio_variance(w, Sigma), 0.0)))
            frontier_points.append(
                {"return": float(target_ret), "volatility": port_vol, "weights": w}
            )
    return frontier_points


def calculate_oos_performance(weights: np.ndarray, returns_oos: pd.DataFrame, rf: float = 0.0):
    """Out-of-sample portfolio performance metrics."""
    port_returns_oos = returns_oos @ weights
    realized_return = float(port_returns_oos.mean() * 252)
    realized_vol = float(port_returns_oos.std() * np.sqrt(252))
    sharpe = (realized_return - rf) / realized_vol if realized_vol > 0 else 0.0

    cumulative_returns = (1.0 + port_returns_oos).cumprod()
    running_max = cumulative_returns.expanding().max()
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = float(drawdown.min())

    return {
        "realized_return": realized_return,
        "realized_vol": realized_vol,
        "sharpe_ratio": sharpe,
        "cumulative_returns": cumulative_returns,
        "max_drawdown": max_drawdown,
    }


@st.cache_data
def prepare_dataset(prices_csv_bytes: Optional[bytes], split_date: str):
    """Load prices (built-in or uploaded CSV) and compute returns & statistics."""
    if prices_csv_bytes is None:
        prices = decode_embedded_prices()
    else:
        prices = pd.read_csv(io.BytesIO(prices_csv_bytes), parse_dates=["Date"], index_col="Date")
        prices = prices.sort_index()
        for col in prices.columns:
            prices[col] = pd.to_numeric(prices[col], errors="coerce")
        prices = prices.ffill().dropna()

    tickers = list(prices.columns)
    raw_returns = prices.pct_change().dropna()
    clean_returns = treat_outliers(raw_returns, threshold=3.0)

    train_returns = clean_returns[clean_returns.index <= split_date]
    test_returns = clean_returns[clean_returns.index > split_date]

    if len(train_returns) < 20 or len(test_returns) < 5:
        # Fallback to 75/25 chronological split if custom CSV has a different date range
        cut = int(len(clean_returns) * 0.75)
        train_returns = clean_returns.iloc[:cut]
        test_returns = clean_returns.iloc[cut:]

    mu_train = train_returns.mean() * 252
    Sigma_train = train_returns.cov() * 252
    annual_returns = mu_train
    annual_volatility = train_returns.std() * np.sqrt(252)

    return {
        "tickers": tickers,
        "prices": prices,
        "raw_returns": raw_returns,
        "clean_returns": clean_returns,
        "train_returns": train_returns,
        "test_returns": test_returns,
        "mu_train": mu_train,
        "Sigma_train": Sigma_train,
        "annual_returns": annual_returns,
        "annual_volatility": annual_volatility,
    }


# ============================================================================
# SIDEBAR NAVIGATION & OPTIONAL CUSTOM DATA UPLOAD
# ============================================================================
with st.sidebar:
    st.markdown("### 📈 CSX Quant")
    st.caption("Markowitz Mean-Variance Portfolio Optimizer")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Executive Summary",
            "Data Explorer",
            "EDA",
            "Optimization Engine",
            "Backtesting",
            "Sensitivity Analysis",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    with st.expander("⚙️ Data Settings (Optional)", expanded=False):
        uploaded_csv = st.file_uploader(
            "Upload custom prices CSV (Date + ticker columns)",
            type=["csv"],
            help="Leave empty to use the built-in validated CSX 9-stock dataset.",
        )
        split_date_input = st.text_input(
            "Train/Test Split Date (YYYY-MM-DD)",
            value=DEFAULT_SPLIT_DATE,
        )

    csv_bytes = uploaded_csv.getvalue() if uploaded_csv is not None else None
    data = prepare_dataset(csv_bytes, split_date_input)
    tickers = data["tickers"]

    st.caption(
        f"**Data:** {'Custom CSV' if uploaded_csv else 'Built-in CSX (9 Stocks)'}  \n"
        f"**Range:** {data['prices'].index[0].strftime('%Y-%m-%d')} → "
        f"{data['prices'].index[-1].strftime('%Y-%m-%d')}"
    )


# ============================================================================
# PAGE 1: EXECUTIVE SUMMARY
# ============================================================================
if page == "Executive Summary":
    st.markdown(
        '<div class="main-title">CSX Portfolio Optimization — Markowitz Mean-Variance Model</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Institutional-grade portfolio optimization across **Cambodia Securities Exchange (CSX)** equities. "
        "Constructs optimal risk-minimizing portfolios using both **Analytical (Closed-Form Lagrangian)** and "
        "**Numerical (SLSQP)** Markowitz Mean-Variance optimization, validated against out-of-sample backtests."
    )

    col1, col2, col3, col4 = st.columns(4)
    train_start = data["train_returns"].index[0].strftime("%Y-%m-%d")
    train_end = data["train_returns"].index[-1].strftime("%Y-%m-%d")
    test_start = data["test_returns"].index[0].strftime("%Y-%m-%d")
    test_end = data["test_returns"].index[-1].strftime("%Y-%m-%d")
    train_pct = len(data["train_returns"]) / len(data["clean_returns"]) * 100
    test_pct = len(data["test_returns"]) / len(data["clean_returns"]) * 100

    with col1:
        st.markdown(
            f"""
            <div class="card-metric">
                <div class="metric-label">Asset Universe</div>
                <div class="metric-value">{len(tickers)}</div>
                <div class="metric-sub">CSX Listed Equities</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="card-metric">
                <div class="metric-label">Observations</div>
                <div class="metric-value">{len(data['prices'])}</div>
                <div class="metric-sub">{data['prices'].index[0].strftime('%Y-%m-%d')} to {data['prices'].index[-1].strftime('%Y-%m-%d')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="card-metric">
                <div class="metric-label">Training Set ({train_pct:.1f}%)</div>
                <div class="metric-value">{len(data['train_returns'])}</div>
                <div class="metric-sub">{train_start} → {train_end}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="card-metric">
                <div class="metric-label">Test Set ({test_pct:.1f}%)</div>
                <div class="metric-value">{len(data['test_returns'])}</div>
                <div class="metric-sub">{test_start} → {test_end}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-header">🏢 Asset Universe Profile (In-Sample)</div>', unsafe_allow_html=True)

    asset_df = pd.DataFrame(
        {
            "Ticker": tickers,
            "Ann. Return (%)": (data["annual_returns"].values * 100),
            "Ann. Volatility (%)": (data["annual_volatility"].values * 100),
        }
    )

    col_left, col_right = st.columns([1, 1.8])
    with col_left:
        st.dataframe(
            asset_df.style.format(
                {"Ann. Return (%)": "{:.2f}%", "Ann. Volatility (%)": "{:.2f}%"}
            ),
            use_container_width=True,
            height=380,
            hide_index=True,
        )
    with col_right:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=asset_df["Ann. Volatility (%)"],
                y=asset_df["Ann. Return (%)"],
                mode="markers+text",
                text=asset_df["Ticker"],
                textposition="top center",
                marker=dict(size=12, color="#2563eb", line=dict(width=1.5, color="white")),
                name="CSX Equities",
            )
        )
        fig.add_hline(y=0, line_dash="dash", line_color="#cbd5e1")
        fig = style_chart(fig, "In-Sample Risk-Return Profile", height=380, hovermode="closest")
        fig.update_layout(xaxis_title="Annualized Volatility (%)", yaxis_title="Annualized Return (%)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">🔬 Methodology Highlights</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.info(
            "**Data Preprocessing:**\n"
            "- Outer-join alignment across all 9 equities with forward-fill & `dropna()`\n"
            "- 3-Sigma outlier treatment (returns clipped to $\\mu \\pm 3\\sigma$)\n"
            "- Chronological Train / Test split (252 trading days annualization)"
        )
    with c2:
        st.info(
            "**Optimization Approaches:**\n"
            "- **Analytical (Closed-Form Lagrangian):** Exact GMV & complete hyperbola ($A, B, C, D$)\n"
            "- **Numerical (SLSQP):** Supports both Long-Only ($w_i \\ge 0$) & Short-Selling constraints\n"
            "- **Out-of-Sample Validation:** Benchmarks GMV portfolios vs. Equal-Weighted ($1/N$)"
        )


# ============================================================================
# PAGE 2: DATA EXPLORER
# ============================================================================
elif page == "Data Explorer":
    st.markdown('<div class="main-title">📊 Data Explorer</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Price History", "Returns Distribution", "Summary Statistics"])

    with tab1:
        selected_tickers = st.multiselect(
            "Select Tickers to Display",
            tickers,
            default=tickers[:4],
        )
        if selected_tickers:
            normalized = (
                data["prices"][selected_tickers] / data["prices"][selected_tickers].iloc[0]
            ) * 100.0
            palette = [
                "#2563eb",
                "#0f172a",
                "#16a34a",
                "#dc2626",
                "#9333ea",
                "#ea580c",
                "#0891b2",
                "#ca8a04",
                "#64748b",
            ]
            fig = go.Figure()
            for i, ticker in enumerate(selected_tickers):
                fig.add_trace(
                    go.Scatter(
                        x=normalized.index,
                        y=normalized[ticker],
                        mode="lines",
                        name=ticker,
                        line=dict(width=2.2, color=palette[i % len(palette)]),
                    )
                )
            fig = style_chart(fig, "Normalized Price Performance (Base = 100)", height=480)
            fig.update_layout(xaxis_title="Date", yaxis_title="Normalized Price (Base 100)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Select at least one ticker to display.")

    with tab2:
        selected_ticker = st.selectbox("Select Ticker", tickers)
        series = data["train_returns"][selected_ticker]
        mean_val = float(series.mean())

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(
                x=series,
                nbinsx=50,
                name=selected_ticker,
                marker_color="#3b82f6",
                opacity=0.82,
            )
        )
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Mean: {mean_val:.6f}",
        )
        fig = style_chart(
            fig, f"{selected_ticker} Daily Returns Distribution (Training Period)", height=440
        )
        fig.update_layout(xaxis_title="Daily Return", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("**Training Period Summary Statistics (3-Sigma Cleaned Returns)**")
        summary_stats = data["train_returns"].describe().T
        summary_stats["skewness"] = data["train_returns"].skew()
        summary_stats["kurtosis"] = data["train_returns"].kurtosis()
        summary_stats["annual_return"] = data["annual_returns"]
        summary_stats["annual_volatility"] = data["annual_volatility"]
        st.dataframe(summary_stats.style.format("{:.6f}"), use_container_width=True)


# ============================================================================
# PAGE 3: EDA
# ============================================================================
elif page == "EDA":
    st.markdown('<div class="main-title">🔍 Exploratory Data Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Correlation Matrix", "Volatility Analysis", "Return Analysis"])

    with tab1:
        corr_matrix = data["train_returns"].corr()
        fig = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale="RdBu_r",
                zmid=0,
                text=np.round(corr_matrix.values, 3),
                texttemplate="%{text}",
                textfont={"size": 11},
                colorbar=dict(title="Correlation"),
            )
        )
        fig = style_chart(fig, "Asset Correlation Matrix (Training Period)", height=560, hovermode="closest")
        st.plotly_chart(fig, use_container_width=True)

        corr_vals = corr_matrix.values.copy()
        np.fill_diagonal(corr_vals, np.nan)
        max_idx = np.unravel_index(np.nanargmax(corr_vals), corr_vals.shape)
        min_idx = np.unravel_index(np.nanargmin(corr_vals), corr_vals.shape)
        avg_corr = float(corr_matrix.values[~np.eye(len(tickers), dtype=bool)].mean())

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(
                "Highest Correlation",
                f"{tickers[max_idx[0]]} – {tickers[max_idx[1]]}: {corr_matrix.iloc[max_idx[0], max_idx[1]]:.3f}",
            )
        with c2:
            st.metric(
                "Lowest Correlation",
                f"{tickers[min_idx[0]]} – {tickers[min_idx[1]]}: {corr_matrix.iloc[min_idx[0], min_idx[1]]:.3f}",
            )
        with c3:
            st.metric("Average Off-Diagonal Correlation", f"{avg_corr:.3f}")

    with tab2:
        vol_df = pd.DataFrame(
            {"Ticker": tickers, "Volatility (%)": data["annual_volatility"].values * 100}
        ).sort_values("Volatility (%)", ascending=False)

        fig = go.Figure(
            data=[
                go.Bar(
                    x=vol_df["Ticker"],
                    y=vol_df["Volatility (%)"],
                    marker_color="#2563eb",
                    text=np.round(vol_df["Volatility (%)"], 2),
                    textposition="outside",
                )
            ]
        )
        fig = style_chart(fig, "Annualized Volatility by Asset (In-Sample)", height=480, hovermode="closest")
        fig.update_layout(xaxis_title="Ticker", yaxis_title="Annualized Volatility (%)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f'<div class="insight-box">'
            f"<b>Highest Volatility:</b> {vol_df.iloc[0]['Ticker']} ({vol_df.iloc[0]['Volatility (%)']:.2f}%) &nbsp;|&nbsp; "
            f"<b>Lowest Volatility:</b> {vol_df.iloc[-1]['Ticker']} ({vol_df.iloc[-1]['Volatility (%)']:.2f}%)"
            f"</div>",
            unsafe_allow_html=True,
        )

    with tab3:
        ret_df = pd.DataFrame(
            {"Ticker": tickers, "Return (%)": data["annual_returns"].values * 100}
        ).sort_values("Return (%)", ascending=False)

        fig = go.Figure(
            data=[
                go.Bar(
                    x=ret_df["Ticker"],
                    y=ret_df["Return (%)"],
                    marker_color=["#16a34a" if r > 0 else "#dc2626" for r in ret_df["Return (%)"]],
                    text=np.round(ret_df["Return (%)"], 2),
                    textposition="outside",
                )
            ]
        )
        fig = style_chart(fig, "Annualized Expected Returns by Asset (In-Sample)", height=480, hovermode="closest")
        fig.update_layout(xaxis_title="Ticker", yaxis_title="Expected Annual Return (%)")
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# PAGE 4: OPTIMIZATION ENGINE
# ============================================================================
elif page == "Optimization Engine":
    st.markdown('<div class="main-title">⚙️ Optimization Engine</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.2, 1.2, 1.4])
    with c1:
        allow_short = st.toggle("Allow Short-Selling", value=True)
    with c2:
        rf_rate = (
            st.number_input(
                "Risk-Free Rate (%)", min_value=0.0, max_value=15.0, value=0.0, step=0.25
            )
            / 100.0
        )
    with c3:
        solver_mode = st.selectbox(
            "Solver Method",
            ["Analytical (Closed-Form Lagrangian)", "Numerical (SLSQP)"]
            if allow_short
            else ["Numerical (SLSQP — Long-Only)"],
        )

    st.markdown("---")

    mu = data["mu_train"].values
    Sigma = data["Sigma_train"].values
    ones = np.ones(len(tickers))

    if allow_short and solver_mode.startswith("Analytical"):
        w_gmv, gmv_ret, gmv_vol = compute_gmv_analytical(Sigma, mu)
        Sigma_inv = np.linalg.inv(Sigma)
        frontier_pts, A, B, C, D = compute_efficient_frontier_analytical(
            mu, Sigma, Sigma_inv, ones, n_points=120
        )
        gmv_success = True
    else:
        w_gmv, gmv_ret, gmv_vol, gmv_success = compute_gmv_numerical(
            Sigma, mu, long_only=not allow_short
        )
        frontier_pts = compute_efficient_frontier_numerical(
            mu, Sigma, n_points=100, long_only=not allow_short
        )
        A = B = C = D = None

    w_tan, tan_ret, tan_vol, tan_sharpe, tan_ok = compute_max_sharpe_numerical(
        Sigma, mu, rf=rf_rate, long_only=not allow_short
    )

    if not gmv_success:
        st.warning("Numerical solver reported a convergence warning; inspect results carefully.")

    gmv_sharpe = (gmv_ret - rf_rate) / gmv_vol if gmv_vol > 0 else 0.0

    # Summary KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("GMV Expected Return", f"{gmv_ret * 100:.4f}%")
    with k2:
        st.metric("GMV Volatility (Risk)", f"{gmv_vol * 100:.4f}%")
    with k3:
        st.metric("GMV Sharpe Ratio", f"{gmv_sharpe:.3f}")
    with k4:
        st.metric("Sum of Weights", f"{w_gmv.sum():.6f}")

    if A is not None:
        with st.expander("📐 Analytical Lagrangian Parameters (A, B, C, D)", expanded=False):
            st.code(
                f"A = {A:.4f}   (1ᵀ Σ⁻¹ 1)\n"
                f"B = {B:.4f}   (1ᵀ Σ⁻¹ μ)\n"
                f"C = {C:.4f}   (μᵀ Σ⁻¹ μ)\n"
                f"D = {D:.4f}   (A·C - B²)\n\n"
                f"Quadratic Risk Function:\n"
                f"σ²(μ_p) = ({A:.4f}·μ_p² - {2*B:.4f}·μ_p + {C:.4f}) / {D:.4f}",
                language="text",
            )

    # Weights table + bar chart
    col_tbl, col_bar = st.columns([1, 1.5])
    weights_df = pd.DataFrame(
        {"Ticker": tickers, "Weight": w_gmv, "Weight (%)": w_gmv * 100.0}
    )

    with col_tbl:
        st.markdown('<div class="section-header">🎯 GMV Portfolio Weights</div>', unsafe_allow_html=True)
        st.dataframe(
            weights_df.style.format({"Weight": "{:.6f}", "Weight (%)": "{:.2f}%"}),
            use_container_width=True,
            height=360,
            hide_index=True,
        )
        if allow_short:
            st.caption(f"Short positions (< 0): {int((w_gmv < -1e-6).sum())} assets")
        else:
            st.caption(
                f"Zero-weight assets: {int((w_gmv <= 1e-6).sum())} | Min weight: {w_gmv.min():.6f}"
            )

    with col_bar:
        st.markdown('<div class="section-header">📊 Allocation Breakdown</div>', unsafe_allow_html=True)
        fig_w = go.Figure(
            data=[
                go.Bar(
                    x=weights_df["Ticker"],
                    y=weights_df["Weight (%)"],
                    marker_color=["#16a34a" if w >= 0 else "#dc2626" for w in weights_df["Weight"]],
                    text=np.round(weights_df["Weight (%)"], 2),
                    textposition="outside",
                )
            ]
        )
        fig_w = style_chart(
            fig_w,
            f"GMV Weights ({'Short-Selling Allowed' if allow_short else 'Long-Only'})",
            height=380,
            hovermode="closest",
        )
        fig_w.update_layout(xaxis_title="Ticker", yaxis_title="Weight (%)")
        st.plotly_chart(fig_w, use_container_width=True)

    # Efficient Frontier chart
    st.markdown('<div class="section-header">📈 Efficient Frontier</div>', unsafe_allow_html=True)
    f_rets = np.array([p["return"] for p in frontier_pts])
    f_vols = np.array([p["volatility"] for p in frontier_pts])

    fig_ef = go.Figure()
    if allow_short:
        eff_mask = f_rets >= gmv_ret
        ineff_mask = f_rets < gmv_ret
        fig_ef.add_trace(
            go.Scatter(
                x=f_vols[ineff_mask] * 100,
                y=f_rets[ineff_mask] * 100,
                mode="lines",
                name="Inefficient Set",
                line=dict(color="#ef4444", width=2.2, dash="dash"),
            )
        )
        fig_ef.add_trace(
            go.Scatter(
                x=f_vols[eff_mask] * 100,
                y=f_rets[eff_mask] * 100,
                mode="lines",
                name="Efficient Frontier",
                line=dict(color="#16a34a", width=3.5),
            )
        )
    else:
        fig_ef.add_trace(
            go.Scatter(
                x=f_vols * 100,
                y=f_rets * 100,
                mode="lines",
                name="Efficient Frontier (Long-Only)",
                line=dict(color="#16a34a", width=3.5),
            )
        )

    fig_ef.add_trace(
        go.Scatter(
            x=data["annual_volatility"].values * 100,
            y=data["annual_returns"].values * 100,
            mode="markers+text",
            name="Individual Assets",
            marker=dict(size=9, color="#64748b"),
            text=tickers,
            textposition="top center",
        )
    )
    fig_ef.add_trace(
        go.Scatter(
            x=[gmv_vol * 100],
            y=[gmv_ret * 100],
            mode="markers",
            name=f"GMV (Risk: {gmv_vol*100:.2f}%, Ret: {gmv_ret*100:.2f}%)",
            marker=dict(size=15, color="#2563eb", symbol="star"),
        )
    )
    if tan_ok and tan_vol <= max(f_vols.max(), data["annual_volatility"].max()) * 1.5:
        fig_ef.add_trace(
            go.Scatter(
                x=[tan_vol * 100],
                y=[tan_ret * 100],
                mode="markers",
                name=f"Max Sharpe (SR: {tan_sharpe:.2f})",
                marker=dict(size=13, color="#f59e0b", symbol="diamond"),
            )
        )

    fig_ef.add_hline(y=0, line_dash="solid", line_color="#cbd5e1", line_width=1)
    fig_ef = style_chart(
        fig_ef,
        "Complete Minimum-Variance Frontier (Hyperbola)"
        if allow_short
        else "Long-Only Efficient Frontier",
        height=560,
        hovermode="closest",
    )
    fig_ef.update_layout(
        xaxis_title="Annualized Volatility (Risk) %",
        yaxis_title="Expected Annual Return %",
    )
    st.plotly_chart(fig_ef, use_container_width=True)


# ============================================================================
# PAGE 5: BACKTESTING
# ============================================================================
elif page == "Backtesting":
    st.markdown(
        '<div class="main-title">📈 Backtesting & Out-of-Sample Performance</div>',
        unsafe_allow_html=True,
    )

    mu = data["mu_train"].values
    Sigma = data["Sigma_train"].values

    w_gmv_short, gmv_ret_short, gmv_vol_short, _ = compute_gmv_numerical(
        Sigma, mu, long_only=False
    )
    w_gmv_long, gmv_ret_long, gmv_vol_long, _ = compute_gmv_numerical(
        Sigma, mu, long_only=True
    )
    w_equal = np.ones(len(tickers)) / len(tickers)
    eq_ret_train = portfolio_return(w_equal, mu)
    eq_vol_train = float(np.sqrt(portfolio_variance(w_equal, Sigma)))

    oos_short = calculate_oos_performance(w_gmv_short, data["test_returns"])
    oos_long = calculate_oos_performance(w_gmv_long, data["test_returns"])
    oos_equal = calculate_oos_performance(w_equal, data["test_returns"])

    # KPI Cards
    strategies = [
        ("GMV (Short-Selling)", oos_short),
        ("GMV (Long-Only)", oos_long),
        ("Equal-Weighted (1/N)", oos_equal),
    ]
    cols = st.columns(3)
    for col, (label, res) in zip(cols, strategies):
        with col:
            st.markdown(
                f"""
                <div class="card-metric">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{res['realized_return']*100:+.2f}%</div>
                    <div class="metric-sub">
                        Vol: {res['realized_vol']*100:.2f}% &nbsp;|&nbsp;
                        Max DD: {res['max_drawdown']*100:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-header">📊 Out-of-Sample Performance Summary</div>', unsafe_allow_html=True)
    perf_df = pd.DataFrame(
        {
            "Portfolio": ["GMV (Short-Selling)", "GMV (Long-Only)", "Equal-Weighted"],
            "Realized Return (%)": [
                oos_short["realized_return"] * 100,
                oos_long["realized_return"] * 100,
                oos_equal["realized_return"] * 100,
            ],
            "Realized Volatility (%)": [
                oos_short["realized_vol"] * 100,
                oos_long["realized_vol"] * 100,
                oos_equal["realized_vol"] * 100,
            ],
            "Sharpe Ratio (rf=0%)": [
                oos_short["sharpe_ratio"],
                oos_long["sharpe_ratio"],
                oos_equal["sharpe_ratio"],
            ],
            "Max Drawdown (%)": [
                oos_short["max_drawdown"] * 100,
                oos_long["max_drawdown"] * 100,
                oos_equal["max_drawdown"] * 100,
            ],
        }
    )
    st.dataframe(
        perf_df.style.format(
            {
                "Realized Return (%)": "{:.4f}",
                "Realized Volatility (%)": "{:.4f}",
                "Sharpe Ratio (rf=0%)": "{:.3f}",
                "Max Drawdown (%)": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown('<div class="section-header">📈 Cumulative Returns (Out-of-Sample)</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=oos_short["cumulative_returns"].index,
            y=oos_short["cumulative_returns"].values,
            mode="lines",
            name="GMV (Short-Selling)",
            line=dict(color="#2563eb", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos_long["cumulative_returns"].index,
            y=oos_long["cumulative_returns"].values,
            mode="lines",
            name="GMV (Long-Only)",
            line=dict(color="#16a34a", width=2.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=oos_equal["cumulative_returns"].index,
            y=oos_equal["cumulative_returns"].values,
            mode="lines",
            name="Equal-Weighted",
            line=dict(color="#dc2626", width=2, dash="dot"),
        )
    )
    fig = style_chart(fig, "Out-of-Sample Growth of $1", height=480)
    fig.update_layout(xaxis_title="Date", yaxis_title="Cumulative Return (Base = 1.0)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-header">⚖️ Expected (In-Sample) vs. Realized (Out-of-Sample)</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame(
        {
            "Portfolio": ["GMV (Short-Selling)", "GMV (Long-Only)", "Equal-Weighted"],
            "Expected Return (%)": [
                gmv_ret_short * 100,
                gmv_ret_long * 100,
                eq_ret_train * 100,
            ],
            "Realized Return (%)": [
                oos_short["realized_return"] * 100,
                oos_long["realized_return"] * 100,
                oos_equal["realized_return"] * 100,
            ],
            "Expected Vol (%)": [
                gmv_vol_short * 100,
                gmv_vol_long * 100,
                eq_vol_train * 100,
            ],
            "Realized Vol (%)": [
                oos_short["realized_vol"] * 100,
                oos_long["realized_vol"] * 100,
                oos_equal["realized_vol"] * 100,
            ],
        }
    )
    comp_df["Return Gap (%)"] = comp_df["Realized Return (%)"] - comp_df["Expected Return (%)"]
    comp_df["Vol Gap (%)"] = comp_df["Realized Vol (%)"] - comp_df["Expected Vol (%)"]

    st.dataframe(
        comp_df.style.format(
            {
                "Expected Return (%)": "{:.4f}",
                "Realized Return (%)": "{:.4f}",
                "Expected Vol (%)": "{:.4f}",
                "Realized Vol (%)": "{:.4f}",
                "Return Gap (%)": "{:+.4f}",
                "Vol Gap (%)": "{:+.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "Note: Gaps between expected and realized performance reflect estimation error and market regime shifts between the in-sample and out-of-sample periods."
    )


# ============================================================================
# PAGE 6: SENSITIVITY ANALYSIS
# ============================================================================
elif page == "Sensitivity Analysis":
    st.markdown('<div class="main-title">🔬 Sensitivity & Stress Analysis</div>', unsafe_allow_html=True)

    analysis_type = st.radio(
        "Select Analysis Type",
        ["Correlation Impact", "Volatility Impact", "Return Impact"],
        horizontal=True,
    )

    mu = data["mu_train"].values
    Sigma = data["Sigma_train"].values
    ones = np.ones(len(tickers))

    if analysis_type == "Correlation Impact":
        corr_baseline = data["train_returns"].corr()

        corr_low = corr_baseline.copy() * 0.5
        np.fill_diagonal(corr_low.values, 1.0)

        corr_high = np.clip(corr_baseline.copy() * 1.5, -0.95, 0.95)
        np.fill_diagonal(corr_high.values, 1.0)

        std_diag = np.diag(np.sqrt(np.diag(Sigma)))
        Sigma_low = std_diag @ corr_low.values @ std_diag
        Sigma_high = std_diag @ corr_high.values @ std_diag

        f_low, _, _, _, _ = compute_efficient_frontier_analytical(
            mu, Sigma_low, np.linalg.inv(Sigma_low), ones, n_points=60
        )
        f_base, _, _, _, _ = compute_efficient_frontier_analytical(
            mu, Sigma, np.linalg.inv(Sigma), ones, n_points=60
        )
        f_high, _, _, _, _ = compute_efficient_frontier_analytical(
            mu, Sigma_high, np.linalg.inv(Sigma_high), ones, n_points=60
        )

        fig = go.Figure()
        scenarios = [
            ("Low Correlation (-50%)", f_low, "#16a34a", 2.5),
            ("Baseline", f_base, "#2563eb", 3.5),
            ("High Correlation (+50%)", f_high, "#dc2626", 2.5),
        ]
        gmv_vols = {}

        for name, pts, color, width in scenarios:
            rets = np.array([p["return"] for p in pts])
            vols = np.array([p["volatility"] for p in pts])
            idx = int(np.argmin(vols))
            gmv_vols[name] = vols[idx]

            fig.add_trace(
                go.Scatter(
                    x=vols * 100,
                    y=rets * 100,
                    mode="lines",
                    name=name,
                    line=dict(color=color, width=width),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[vols[idx] * 100],
                    y=[rets[idx] * 100],
                    mode="markers",
                    name=f"GMV ({name}): {vols[idx]*100:.2f}% vol",
                    marker=dict(size=12, color=color, symbol="star"),
                )
            )

        fig = style_chart(
            fig, "Impact of Cross-Asset Correlation on the Efficient Frontier", height=560, hovermode="closest"
        )
        fig.update_layout(xaxis_title="Annualized Volatility (%)", yaxis_title="Expected Return (%)")
        st.plotly_chart(fig, use_container_width=True)

        v_low = gmv_vols["Low Correlation (-50%)"]
        v_base = gmv_vols["Baseline"]
        v_high = gmv_vols["High Correlation (+50%)"]
        st.markdown(
            f'<div class="insight-box">'
            f"<b>GMV Volatility:</b> Low Corr = <b>{v_low*100:.4f}%</b> &nbsp;|&nbsp; "
            f"Baseline = <b>{v_base*100:.4f}%</b> &nbsp;|&nbsp; "
            f"High Corr = <b>{v_high*100:.4f}%</b><br>"
            f"<b>Diversification Gain (High → Low):</b> {(v_high - v_low)*100:.4f}% risk reduction "
            f"({(1 - v_low / v_high)*100:.1f}% improvement)."
            f"</div>",
            unsafe_allow_html=True,
        )

    elif analysis_type == "Volatility Impact":
        c1, c2, c3 = st.columns([1.2, 1.5, 1])
        with c1:
            selected_asset = st.selectbox("Select Asset to Shock", tickers)
        with c2:
            vol_scale = st.slider("Volatility Multiplier", 0.5, 2.0, 1.0, 0.1)
        with c3:
            long_only_shock = st.toggle("Long-Only Constraint", value=False)

        asset_idx = tickers.index(selected_asset)
        Sigma_mod = Sigma.copy()
        Sigma_mod[asset_idx, :] *= vol_scale
        Sigma_mod[:, asset_idx] *= vol_scale

        if long_only_shock:
            w_base, _, _, _ = compute_gmv_numerical(Sigma, mu, long_only=True)
            w_mod, _, _, _ = compute_gmv_numerical(Sigma_mod, mu, long_only=True)
        else:
            w_base, _, _ = compute_gmv_analytical(Sigma, mu)
            w_mod, _, _ = compute_gmv_analytical(Sigma_mod, mu)

        m1, m2 = st.columns(2)
        with m1:
            st.metric(f"Baseline {selected_asset} Weight", f"{w_base[asset_idx]*100:.2f}%")
        with m2:
            st.metric(
                f"Shocked {selected_asset} Weight (Vol × {vol_scale:.1f})",
                f"{w_mod[asset_idx]*100:.2f}%",
                delta=f"{(w_mod[asset_idx] - w_base[asset_idx])*100:+.2f}%",
            )

        comp_df = pd.DataFrame(
            {
                "Ticker": tickers,
                "Baseline Weight (%)": w_base * 100,
                "Modified Weight (%)": w_mod * 100,
                "Change (%)": (w_mod - w_base) * 100,
            }
        )
        st.dataframe(
            comp_df.style.format(
                {
                    "Baseline Weight (%)": "{:.2f}",
                    "Modified Weight (%)": "{:.2f}",
                    "Change (%)": "{:+.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info(
            "**Note:** Global Minimum Variance (GMV) portfolio weights depend solely on the covariance "
            "matrix $\\Sigma$ and are completely independent of expected returns $\\mu$. Changes in expected "
            "returns shift the GMV portfolio's expected return vertically without changing its asset weights."
        )
        selected_asset = st.selectbox("Inspect Asset", tickers)
        idx = tickers.index(selected_asset)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"""
                <div class="card-metric">
                    <div class="metric-label">{selected_asset} Expected Annual Return</div>
                    <div class="metric-value">{mu[idx]*100:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="card-metric">
                    <div class="metric-label">{selected_asset} Annual Volatility</div>
                    <div class="metric-value">{np.sqrt(Sigma[idx, idx])*100:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown(
    f"<div style='text-align: center; color: #64748b; font-size: 0.85rem;'>"
    f"CSX Portfolio Optimization Dashboard | Markowitz Mean-Variance Model | "
    f"Data Period: {data['prices'].index[0].strftime('%Y-%m-%d')} to "
    f"{data['prices'].index[-1].strftime('%Y-%m-%d')}"
    f"</div>",
    unsafe_allow_html=True,
)
