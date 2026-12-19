Starter notes for Ada's knowledge base (D58 step 2). Written by Claude from general electronics knowledge on
2026-12-19, NOT yet checked against datasheets: every answer built from them is marked "from Ada's notes".
One file per kind; each "## " section becomes one retrieval chunk. Replace or extend with datasheet passages
(with page numbers) as they are added.

Sections added 2026-12-19 (K-35), each fact checked against these sources before writing:
- board.md "16x2 LCD": Hantronix HD44780 LCD datasheet (pin table), applied-ee.github.io HD44780 page (10 kohm
  contrast potentiometer), Cirkit Designer 16x2 LCD page (4-bit mode, 220 ohm backlight resistor).
- board.md "I2C LCD backpack": SunFounder I2C LCD1602 docs (PCF8574, default 0x27, sometimes 0x3F),
  docs.arduino.cc Wire reference (Uno SDA A4, SCL A5).
- board.md "Ultrasonic sensor (HC-SR04)": HC-SR04 user manuals (Cytron, ElecFreaks): 10 us trigger, us / 58 = cm,
  2 cm to 4 m, 60 ms measurement cycle.
- board.md "Temperature and humidity sensor (DHT11)": DHT11 datasheets (D-Robotics, Aosong via USC): 0 to 50 C
  within 2 C, 20 to 90% RH within 5%, 3 to 5.5 V, 5 kohm pull-up; AZ-Delivery sheet (10 kohm, 1 reading per second).
- board.md "Relay modules": Cirkit Designer relay module pages (VCC, GND, IN, COM, NO, NC, flyback diode),
  Wokwi relay module reference (active-low modules).
- other.md "Voltage regulator (7805)": TI LM340/LM7805 datasheet (pins 1 input, 2 ground, 3 output; 0.33 uF and
  0.1 uF test capacitors), LM7805CT listing (2 V dropout at 1 A, 35 V max input).
