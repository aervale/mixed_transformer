# Project Description
<img width="384" height="384" alt="image" src="https://github.com/user-attachments/assets/11dcd1fc-da09-405e-9e7a-905f4ccfbce1" />

This project was heavily inspired by Andrej Karpathy's Machine Learning course on Youtube. The goal was to create a token-level decode only transformer that could generate a text close to a mix between Harry Potter and Shakespeare's text.

# Results

Compared to a Harry Potter only model, this model generated text of an overall much worse quality.
Harry Potter transformer text:

> You saw you leaving every day to North Tower? You had to come and stay here, then!”
> For Harry said nothing. He grit the dark-haired and all too, wondering where he was here and a pair. Every small heads was glinting and distinctly through long dark green fireplaces that stood the a werewolf apart from a severed figure of all the talking wrappings.

Harry Potter/Shakespeare transformer text:

> So please it quickly,Not to trot!FALSTAFF. From Cromwell, my good Ned, hath it intends; Arthur hath left unsan to, forty pounds to make.[He gives this hand]; for this dance,Hamap embold, sir, that thou canst e'erpossess Cupid the gallows of my house,And to the base Welsh Larty currance of sullen and filthy and boys-From which detest of merriment.

Though the two models trained for comparable amounts of time, the losses reflect the better quality of the single-sourced Transformer. While the Harry Potter transformer's validation never diverged from training loss, reaching a low of 1.42, the mixed transformer's validation loss diverged at 4.92, never successfully generating a satisfactory mix of the two sources.
