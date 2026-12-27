# Board / module
## Arduino Uno
The Arduino Uno uses an ATmega328P at 16 MHz with 5 V logic. It has 14 digital input/output pins (6 can output PWM) and 6 analog inputs. It can be powered over USB or from 7 to 12 V on the barrel jack. Keep each output pin to about 20 mA; drive motors and other heavy loads through a transistor or driver module.
## Modules
Small boards with a few labelled pins (sensors, displays, drivers) are modules. Their pin labels, such as VCC, GND, SDA, SCL, TRIG or ECHO, say how to wire them.
## 16x2 LCD
A 16x2 character LCD (HD44780 controller) has 16 pins: 1 VSS ground, 2 VDD 5 V, 3 V0 contrast, 4 RS, 5 R/W, 6 E, 7 to 14 D0 to D7, 15 A backlight anode, 16 K backlight cathode. V0 goes to the middle pin of a 10 kohm potentiometer between 5 V and ground; if the screen looks dead or shows only blocks, turn that potentiometer first. R/W goes to ground for writing. In 4-bit mode only D4 to D7 are used, so an Arduino needs RS, E and D4 to D7, with the LiquidCrystal library. The backlight anode goes to 5 V through a resistor such as 220 ohm, the cathode to ground.
## I2C LCD backpack
Many LCDs have a small I2C board (PCF8574 chip) soldered to the back. Then only 4 wires are needed: GND, VCC (5 V), SDA and SCL. On an Arduino Uno, SDA is A4 and SCL is A5. The usual address is 0x27, sometimes 0x3F; an I2C scanner sketch finds it. The small potentiometer on the backpack sets the contrast.
## Ultrasonic sensor (HC-SR04)
The HC-SR04 has 4 pins: VCC (5 V), Trig, Echo and GND. A pulse of at least 10 microseconds on Trig starts a measurement; Echo then stays high for a time that matches the distance. Distance in cm = echo time in microseconds / 58. It measures about 2 cm to 4 m. Wait about 60 ms between measurements. On an Arduino, pulseIn(echoPin, HIGH) measures the echo time.
## Temperature and humidity sensor (DHT11)
The DHT11 (a small blue box with a grid) measures temperature from 0 to 50 C (within 2 C) and humidity from 20 to 90% (within 5%) over one data wire. It runs from 3 to 5.5 V. The data pin needs a pull-up resistor of about 5 kohm to 10 kohm to VCC; 3-pin modules already have it on board. Read it no faster than about once a second.
## Relay modules
A relay module lets a small signal switch a separate circuit. Control pins: VCC (5 V), GND and IN (from a digital pin). Load side: COM, NO (normally open: connected to COM when the relay is on) and NC (normally closed: connected to COM when it is off). Most modules already have the transistor and flyback diode on board; a bare relay needs both. Some modules switch on when IN is LOW. Mains voltage on the load side is dangerous: leave mains wiring to someone qualified.
