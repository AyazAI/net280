"""Characters X counts as 1 and that survive copy and paste: 11 weight bits each."""
import unicodedata as U
def ok(c):
    s=chr(c);k=U.category(s)
    return (k[0] in 'LN' and k!='Lm' and U.bidirectional(s) in ('L','EN') and U.combining(s)==0
            and U.normalize('NFC',s)==s)
CHAR={}
for c in range(0x21,0x1100):
    if ok(c):CHAR.setdefault(c%2048,chr(c))
