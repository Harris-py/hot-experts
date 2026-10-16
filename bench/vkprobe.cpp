#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstring>
#include <vector>
int main(){
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_2;
  const char* ext[]={"VK_KHR_portability_enumeration"};
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo=&ai;
  ci.flags=VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR; ci.enabledExtensionCount=1; ci.ppEnabledExtensionNames=ext;
  VkInstance inst; if(vkCreateInstance(&ci,nullptr,&inst)){puts("no instance");return 1;}
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,nullptr); std::vector<VkPhysicalDevice> d(n); vkEnumeratePhysicalDevices(inst,&n,d.data());
  for(auto p:d){
    VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(p,&pr); printf("== %s api %u.%u\n",pr.deviceName,VK_VERSION_MAJOR(pr.apiVersion),VK_VERSION_MINOR(pr.apiVersion));
    uint32_t m=0; vkEnumerateDeviceExtensionProperties(p,nullptr,&m,nullptr); std::vector<VkExtensionProperties> e(m); vkEnumerateDeviceExtensionProperties(p,nullptr,&m,e.data());
    bool has=false; for(auto&x:e){ if(strstr(x.extensionName,"integer_dot")||strstr(x.extensionName,"8bit")||strstr(x.extensionName,"float16_int8")) printf("  ext %s\n",x.extensionName); if(!strcmp(x.extensionName,"VK_KHR_shader_integer_dot_product")) has=true;}
    VkPhysicalDeviceShaderIntegerDotProductProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; if(has) p2.pNext=&dp; vkGetPhysicalDeviceProperties2(p,&p2);
    if(has) printf("  4x8 packed signed accelerated=%u mixed=%u\n",dp.integerDotProduct4x8BitPackedSignedAccelerated,dp.integerDotProduct4x8BitPackedMixedSignednessAccelerated);
    VkPhysicalDeviceShaderFloat16Int8Features f8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2}; f2.pNext=&f8; vkGetPhysicalDeviceFeatures2(p,&f2);
    printf("  shaderInt8=%u shaderFloat16=%u\n",f8.shaderInt8,f8.shaderFloat16);
  }
}
