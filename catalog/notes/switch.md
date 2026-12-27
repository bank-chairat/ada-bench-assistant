# Switch / push button
## Tactile push buttons
A common 4-leg breadboard push button has its legs connected in two pairs; pressing it connects the pairs. Place it across the breadboard's centre gap.
## Reading a button
A button input needs a pull-up or pull-down resistor (often 10 kohm) so the pin is not left floating. On an Arduino, pinMode(pin, INPUT_PULLUP) turns on an internal pull-up; the pin then reads LOW when the button is pressed.
