import json

def convert_json_to_poems_format(json_file_path, output_file_path):
    """
    将JSON格式的诗词数据转换为指定格式的文本文件
    
    格式：标题|诗句1，诗句2，诗句3，诗句4
    示例：宫词|玉楼天半起笙歌，风送宫嫔笑语和。月殿影开闻夜漏，水晶帘卷近秋河。
    
    Args:
        json_file_path (str): JSON文件路径
        output_file_path (str): 输出文件路径
    """
    try:
        # 1. 读取JSON文件
        with open(json_file_path, 'r', encoding='utf-8') as f:
            poems_data = json.load(f)
        
        print(f"成功读取 {len(poems_data)} 首诗词")
        
        # 2. 准备输出文件
        with open(output_file_path, 'w', encoding='utf-8') as f:
            poem_count = 0
            
            for poem in poems_data:
                try:
                    # 提取信息
                    title = poem.get('title', '无题')
                    paragraphs = poem.get('paragraphs', [])
                    
                    # 检查是否有内容
                    if not paragraphs:
                        continue
                    
                    # 处理段落，去除空行
                    lines = [line.strip() for line in paragraphs if line.strip()]
                    
                    if not lines:
                        continue
                    
                    # 将诗句连接起来，使用逗号或句号分隔（根据原格式）
                    # 注意：这里根据你的示例，使用"，"连接，但实际可能有些诗用"。"连接
                    # 我们可以保持原诗的标点不变
                    content = "".join(lines)  # 直接拼接，保持原标点
                    
                    # 写入文件，格式：标题|内容
                    f.write(f"{title}|{content}\n")
                    poem_count += 1
                    
                except Exception as e:
                    print(f"处理诗词时出错（ID: {poem.get('id', '未知')}）: {str(e)}")
                    continue
        
        print(f"成功转换 {poem_count} 首诗词")
        print(f"已保存到: {output_file_path}")
        
        # 3. 显示前几首作为示例
        print("\n前5首转换后的诗词：")
        with open(output_file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i < 5:
                    print(f"{i+1}. {line.strip()}")
                else:
                    break
        
        return poem_count
        
    except FileNotFoundError:
        print(f"错误：找不到文件 {json_file_path}")
        return 0
    except json.JSONDecodeError:
        print(f"错误：文件 {json_file_path} 不是有效的JSON格式")
        return 0
    except Exception as e:
        print(f"转换过程中发生错误: {str(e)}")
        return 0

def convert_with_detailed_processing(json_file_path, output_file_path):
    """
    更详细处理版本的转换函数，可以处理更复杂的诗词格式
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            poems_data = json.load(f)
        
        print(f"读取到 {len(poems_data)} 首诗词")
        
        poem_count = 0
        with open(output_file_path, 'w', encoding='utf-8') as f:
            for poem in poems_data:
                try:
                    title = poem.get('title', '无题')
                    paragraphs = poem.get('paragraphs', [])
                    
                    if not paragraphs:
                        continue
                    
                    # 更细致的处理：合并段落，但保持原标点
                    content_parts = []
                    for para in paragraphs:
                        if para.strip():
                            content_parts.append(para.strip())
                    
                    if not content_parts:
                        continue
                    
                    # 合并所有内容部分
                    content = "".join(content_parts)
                    
                    # 写入文件
                    f.write(f"{title}|{content}\n")
                    poem_count += 1
                    
                except Exception as e:
                    print(f"处理出错（标题: {poem.get('title', '未知')}）: {str(e)}")
                    continue
        
        print(f"\n转换完成！")
        print(f"总诗词数: {len(poems_data)}")
        print(f"成功转换: {poem_count}")
        print(f"输出文件: {output_file_path}")
        
        return poem_count
        
    except Exception as e:
        print(f"错误: {str(e)}")
        return 0

def main():
    # 文件路径
    json_file = "poet.song.11000.json"  # 你的JSON文件路径
    output_file = "poems_formatted_3.txt"  # 输出文件路径
    
    print("=" * 60)
    print("诗词格式转换工具")
    print("=" * 60)
    
    # 方法1：基础转换
    print("\n使用基础转换方法...")
    count1 = convert_json_to_poems_format(json_file, output_file)
    
    # 方法2：详细处理转换（如果需要）
    # print("\n使用详细处理转换方法...")
    # output_file2 = "poems_formatted_detailed.txt"
    # count2 = convert_with_detailed_processing(json_file, output_file2)
    
    print("\n" + "=" * 60)
    print("转换完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()