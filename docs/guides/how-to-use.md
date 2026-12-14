# How to use the engineer console

[Back to the main README](../../README.md) | [Watch the screen recording](../images/demo/engineer_tour.mp4)

For engineers. No programming is needed: you only use a web page.
Someone technical starts the system once and gives you a username and password
([how](docker.md)). Then open the address they give you, on their computer `http://127.0.0.1:8000/ui/`.

The pictures use NASA's simulated engine data.

## 1. Sign in

Type the username and password you were given, then press Sign in.

![Sign in](../images/tour/step-01.png)

## Warnings

When an engine needs attention, a warning pops up at the bottom right of every page, and the red number beside
**Alerts** counts what is still to do. **Open engine** takes you there. The cross closes the warning until
there is a new one.

![Warning pop-up on the Overview](../images/console/warning.png)

## 2. No real engines? Use the Simulator

It plays recorded engine readings in, as if your engines were flying.

![No real engines? Use the Simulator](../images/tour/step-02.png)

## 3. Press Play

Readings start to arrive. With real engines this page is not needed.

![Press Play](../images/tour/step-03.png)

## 4. See all your engines at once

Needs attention now, keep an eye on it, or healthy. These are the counts.

![See all your engines at once](../images/tour/step-04.png)

## 5. The worst engine comes first

Each card shows the flights left and the likely range. Click a card to open the engine.

![The worst engine comes first](../images/tour/step-05.png)

## 6. Read the advice

Flights left, the likely range and the next step. Plan around the lower number.

![Read the advice](../images/tour/step-06.png)

## 7. See the reasons

Which sensor readings took flights off the estimate, in order of how much.

![See the reasons](../images/tour/step-07.png)

## 8. See them on the engine

Red takes off the most. It shows what moved the estimate, not which part is broken.

![See them on the engine](../images/tour/step-08.png)

## 9. Follow the trend

A line going down means the engine is wearing out. Move the mouse to read any flight.

![Follow the trend](../images/tour/step-09.png)

## 10. Check the alerts

Every time an engine gets worse you get an alert. It waits here until someone acts.

![Check the alerts](../images/tour/step-10.png)

## 11. Say what you did

Tick one answer, add a note if you like, then press Mark as done.

![Say what you did](../images/tour/step-11.png)

## 12. The model in use

The program making the estimates, and how far off it typically is.

![The model in use](../images/tour/step-12.png)

## 13. Ask it to learn again

Pick a reason and press Start retraining. Nothing changes until you approve.

![Ask it to learn again](../images/tour/step-13.png)

## 14. Watch it learn

The bar shows how far it is and about how long is left. You can leave the page.

![Watch it learn](../images/tour/step-14.png)

## 15. Compare old and new

Both were tested on engines they did not learn from. Better or worse is written out.

![Compare old and new](../images/tour/step-15.png)

## 16. You decide

Approve and go live to use the new model, or Reject to keep the current one.

![You decide](../images/tour/step-16.png)

## 17. Help

Your daily routine and what every word means.

![Help](../images/tour/step-17.png)

## 18. Everything is recorded

My activity lists what you did and when.

![Everything is recorded](../images/tour/step-18.png)

## 19. Sign out

Press this button when you finish, especially on a shared computer.

![Sign out](../images/tour/step-19.png)
