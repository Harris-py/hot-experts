#include <vulkan/vulkan.h>
#include <cstdio>
#include <vector>
int main(){
  VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO}; ai.apiVersion=VK_API_VERSION_1_2;
  const char* ext[]={"VK_KHR_portability_enumeration"};
  VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo=&ai; ci.flags=VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR; ci.enabledExtensionCount=1; ci.ppEnabledExtensionNames=ext;
  VkInstance inst; vkCreateInstance(&ci,nullptr,&inst);
  uint32_t n=0; vkEnumeratePhysicalDevices(inst,&n,nullptr); std::vector<VkPhysicalDevice> d(n); vkEnumeratePhysicalDevices(inst,&n,d.data());
  for(auto p:d){
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2}; p2.pNext=&sg; vkGetPhysicalDeviceProperties2(p,&p2);
    auto o=sg.supportedOperations;
    printf("%s: subgroup size %u, compute stage %s\n  basic %d vote %d arith %d ballot %d shuffle %d shuffle_rel %d clustered %d quad %d\n", p2.properties.deviceName, sg.subgroupSize, (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)?"yes":"no",
      !!(o&VK_SUBGROUP_FEATURE_BASIC_BIT), !!(o&VK_SUBGROUP_FEATURE_VOTE_BIT), !!(o&VK_SUBGROUP_FEATURE_ARITHMETIC_BIT), !!(o&VK_SUBGROUP_FEATURE_BALLOT_BIT), !!(o&VK_SUBGROUP_FEATURE_SHUFFLE_BIT), !!(o&VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT), !!(o&VK_SUBGROUP_FEATURE_CLUSTERED_BIT), !!(o&VK_SUBGROUP_FEATURE_QUAD_BIT));
  }
}
