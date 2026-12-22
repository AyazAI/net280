# net280

**A neural network that fits in one X post. 280 characters, code and weights included. It reads handwritten digits and gets 91.4% of them right.**

![Drawing digits and watching the post read them](demo.gif)

This is all of it:

```js
f=$=>{for(s=b=j=0;j<30;++j%3||(s>b&&(b=s,r=j/3-1),s=0))$.map((v,i)=>h+="ໃϩϮȜནԼϼฎ୮Ǐ༭ඛʩଝȰӣΤΆSဠႀǈຏɼϥкณༀվûกȹÓඟйAտဝကǇӐཧǡǁȎଦãПϯѰԉϝȞɉဠԜຣက൚ဌကଐྋၽǡဠϳǱĞqӼǇԞ²ĂஇΧຆ0ӻ༧ɾྌϿମ༦ǯƀӼϯϘကӐΌήpႼƄကཌʇ༨ԸƁฤಅɹྋԵ8ཇϿƎǝ૫ཆ۵ĸŁԾǿӾFསϿԟĤ༤ષ".charCodeAt((i=j*47+(i/84|0)*7+i%28/3)/11)>>i%11&1?v:-v,h=0),s=h*h-s;return r}
```

`f` takes a 28×28 picture as a flat list of 784 brightness values and returns the digit it sees. There is nothing to install or download.

## Try it

Open the [live demo](https://ayazai.github.io/net280/) or `index.html`, draw a digit, and the post reads it. The post sits in an editable box, so you can change a letter in the quotes and watch it get worse, or paste in someone else's.

To run the full test in the page, serve the folder first: `python3 -m http.server`, then open http://localhost:8000.

To check the score from the command line (Node 18.14 or later):

```
$ node score.mjs
280 characters by X's count
9144 of 10000 right: 91.44%
```

## How it fits

- **The letters are the weights.** X counts most characters below U+1100 as one, whichever alphabet they come from. Each letter in the quotes carries 11 yes-or-no weights in the low bits of its character code. 129 letters hold 1,419 bits.
- **Every weight is +1 or −1.** There are 30 units, three per digit. Each one adds up the picture in 3×3 pixel blocks, with a plus or minus sign per block.
- **The nonlinearity is squaring.** A digit's score is a² − b² + c² over its three units, and the highest score wins. `s=h*h-s` does all of that.
- **The edges are shared.** MNIST pictures have blank borders, so neighbouring units overlap their border weights: 47 bits each where a full grid needs more.
- **Only letters that survive a post.** Training ends with a search that changes one character at a time and only allows left-to-right letters and numbers that Unicode normalization leaves alone.
- **Why `$`?** X reads `x.map` as a web address, because .map is a real domain ending, and charges 23 characters for it. `$.map` gets through.

## Beat it

Can you get past 91.44% in 280 characters? The rules:

1. One JavaScript expression that evaluates to a function, or defines `f`.
2. It takes 784 values from 0 to 255 and returns a digit from 0 to 9.
3. 280 or fewer by X's own count, and it must still work when copied back out of a post.
4. `node score.mjs yours.txt` gives your score.

| Score | Characters | By |
|---|---|---|
| 91.44% | 280 | the original |

Open a pull request to add yours.

## Train your own

```
cd train
pip install torch numpy
mkdir data
curl -o data/mnist.npz https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
python fit.py 7 100          # seed, epochs
python squeeze.py 7 8        # seed, passes
python squeeze.py 7 4 50000  # keep going, using more of the training data
```

The finished post lands in `data/post7.txt`. Seeds were compared on 5,000 held-out training pictures, and the test set was used to score the final post. The post got 93.8% on those 5,000, which helped pick it, so 91.4% is the number to trust. A different PyTorch version may give a slightly different network.

## What it can't do

It reads one digit at a time, centred and sized like MNIST. The demo page does that framing for you before the post sees the picture. Fives are its weakest digit, at 84%.

## Earlier work

Tiny models in tweets have been done before. [Tweetifiers](https://www.rossboczar.com/tweetifiers.html) (2016) fitted trained song-genre classifiers, one of them a neural net, into 140 characters. Adam Obeng's [neural network in a single tweet](https://adamobeng.com/how-to-write-a-neural-network-in-a-single-tweet/) is the training code.

## License

MIT for the code. `t10k.bin.gz` is the MNIST test set by Yann LeCun, Corinna Cortes and Christopher Burges, repacked, and is not covered by that licence.
