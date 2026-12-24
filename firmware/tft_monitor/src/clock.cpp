// SystemClock_Config() cua variant generic H523 la ham rong, phai tu cau hinh.
// Lay tu firmware da chay tren board nay (testServo/stm32h523): HSE 8 MHz -> 96 MHz, USB 48 MHz.
#include <Arduino.h>

extern "C" void SystemClock_Config(void)
{
  /* Gọi rất sớm khi khởi động (sau HAL_Init).
     Thanh ghi backup TAMP giữ qua reset: BKP3 = RCC->RSR (nguyên nhân reset) lần boot này,
     BKP2 = số lần tự reset vì USB còn dở (do bootloader nhảy thẳng sang). */
  bool stale = (RCC->APB2ENR & RCC_APB2ENR_USBEN) != 0; /* USB đã bật = bootloader nhảy thẳng sang */
  __HAL_RCC_RTCAPB_CLK_ENABLE();
  HAL_PWR_EnableBkUpAccess();
  TAMP->BKP3R = RCC->RSR;
  RCC->RSR |= RCC_RSR_RMVF;
  if (stale) {
    TAMP->BKP2R = TAMP->BKP2R + 1;
    NVIC_SystemReset(); /* trạng thái USB/clock do bootloader để lại -> reset sạch */
  }
  for (unsigned i = 0; i < sizeof(NVIC->ICER) / sizeof(NVIC->ICER[0]); i++) {
    NVIC->ICER[i] = 0xFFFFFFFFUL;
    NVIC->ICPR[i] = 0xFFFFFFFFUL;
  }
  __HAL_RCC_USB_FORCE_RESET();
  __HAL_RCC_USB_RELEASE_RESET();

  RCC_OscInitTypeDef osc = {};
  RCC_ClkInitTypeDef clk = {};
  RCC_PeriphCLKInitTypeDef per = {};

  HAL_PWREx_ControlVoltageScaling(PWR_REGULATOR_VOLTAGE_SCALE1);
  while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  osc.HSEState = RCC_HSE_ON;
  osc.PLL.PLLState = RCC_PLL_ON;
  osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  osc.PLL.PLLM = 1;                       /* 8 MHz */
  osc.PLL.PLLN = 48;                      /* VCO 384 MHz */
  osc.PLL.PLLP = 4;                       /* 96 MHz SYSCLK */
  osc.PLL.PLLQ = 8;                       /* 48 MHz cho USB */
  osc.PLL.PLLR = 2;
  osc.PLL.PLLRGE = RCC_PLL1_VCIRANGE_3;   /* 8..16 MHz */
  osc.PLL.PLLVCOSEL = RCC_PLL1_VCORANGE_WIDE;
  osc.PLL.PLLFRACN = 0;
  if (HAL_RCC_OscConfig(&osc) != HAL_OK) { while (1) {} }

  clk.ClockType = RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_PCLK1 |
                  RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_PCLK3;
  clk.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  clk.AHBCLKDivider = RCC_SYSCLK_DIV1;
  clk.APB1CLKDivider = RCC_HCLK_DIV1;
  clk.APB2CLKDivider = RCC_HCLK_DIV1;
  clk.APB3CLKDivider = RCC_HCLK_DIV1;
  if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_3) != HAL_OK) { while (1) {} }

  /* HAL chỉ bật nhánh P của PLL1; tự bật nhánh Q rồi chọn làm clock USB */
  __HAL_RCC_PLL1_CLKOUT_ENABLE(RCC_PLL1_DIVQ);
  per.PeriphClockSelection = RCC_PERIPHCLK_USB;
  per.UsbClockSelection = RCC_USBCLKSOURCE_PLL1Q;
  if (HAL_RCCEx_PeriphCLKConfig(&per) != HAL_OK) { while (1) {} }
}
