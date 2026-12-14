// SystemClock_Config() cua variant generic H523 la ham rong.
// HSE 8 MHz -> PLL1: SYSCLK 240 MHz, PLL1Q 48 MHz (USB, SPI1). ICACHE bat bang cacheOn().
// Dua tren cau hinh 96 MHz da chay (testServo/stm32h523), nang len 240 MHz (VOS0, 5 wait state).
#include <Arduino.h>

extern "C" void SystemClock_Config(void)
{
  bool stale = (RCC->APB2ENR & RCC_APB2ENR_USBEN) != 0;   // bootloader nhay thang sang
  if (stale) NVIC_SystemReset();
  for (unsigned i = 0; i < sizeof(NVIC->ICER) / sizeof(NVIC->ICER[0]); i++) {
    NVIC->ICER[i] = 0xFFFFFFFFUL;
    NVIC->ICPR[i] = 0xFFFFFFFFUL;
  }
  __HAL_RCC_USB_FORCE_RESET();
  __HAL_RCC_USB_RELEASE_RESET();

  RCC_OscInitTypeDef osc = {};
  RCC_ClkInitTypeDef clk = {};
  RCC_PeriphCLKInitTypeDef per = {};

  HAL_PWREx_ControlVoltageScaling(PWR_REGULATOR_VOLTAGE_SCALE0);
  while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) {}

  osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  osc.HSEState = RCC_HSE_ON;
  osc.PLL.PLLState = RCC_PLL_ON;
  osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  osc.PLL.PLLM = 1;                 // 8 MHz
  osc.PLL.PLLN = 60;                // VCO 480 MHz
  osc.PLL.PLLP = 2;                 // 240 MHz
  osc.PLL.PLLQ = 10;                // 48 MHz
  osc.PLL.PLLR = 2;
  osc.PLL.PLLRGE = RCC_PLL1_VCIRANGE_3;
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
  if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_5) != HAL_OK) { while (1) {} }
  __HAL_FLASH_SET_PROGRAM_DELAY(FLASH_PROGRAMMING_DELAY_2);

  __HAL_RCC_PLL1_CLKOUT_ENABLE(RCC_PLL1_DIVQ);
  per.PeriphClockSelection = RCC_PERIPHCLK_USB;
  per.UsbClockSelection = RCC_USBCLKSOURCE_PLL1Q;
  if (HAL_RCCEx_PeriphCLKConfig(&per) != HAL_OK) { while (1) {} }

  __HAL_FLASH_PREFETCH_BUFFER_ENABLE();
}

// Goi SAU Serial.begin(): USB CDC cua core tat ICACHE (doc UID khi cache bat se HardFault), lam ca
// chuong trinh cham han. Danh dau vung UID/OTP (0x08FFF000..) la khong cache bang MPU roi bat lai.
void cacheOn()
{
  HAL_MPU_Disable();
  MPU_Attributes_InitTypeDef attr = {};
  attr.Number = MPU_ATTRIBUTES_NUMBER0;
  attr.Attributes = INNER_OUTER(MPU_NOT_CACHEABLE);
  HAL_MPU_ConfigMemoryAttributes(&attr);
  MPU_Region_InitTypeDef r = {};
  r.Enable = MPU_REGION_ENABLE;
  r.Number = MPU_REGION_NUMBER0;
  r.BaseAddress = 0x08FFF000UL;
  r.LimitAddress = 0x08FFFFFFUL;
  r.AttributesIndex = MPU_ATTRIBUTES_NUMBER0;
  r.AccessPermission = MPU_REGION_ALL_RO;
  r.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
  r.IsShareable = MPU_ACCESS_NOT_SHAREABLE;
  HAL_MPU_ConfigRegion(&r);
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
  HAL_ICACHE_Enable();
  // thu doc UID ngay: cau hinh MPU sai thi chet luc boot, khong doi den luc cam USB vao may tinh
  (void)HAL_GetUIDw0();
}
